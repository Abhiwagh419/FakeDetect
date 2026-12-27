import io
import os
import threading
import time
from collections import defaultdict, deque
import traceback

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from PIL import Image

from config import MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES, MODEL_INFO, REPORTS_DIR
from utils.validation import (
    ValidationError, validate_extension, validate_mimetype,
    validate_size, validate_signature, secure_filename,
)
from services import model_service, history_service, analysis_service, report_service, robustness_service

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
# comma-separated list, e.g. "https://fakedetect.vercel.app"
CORS(app, origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","))

history_service.init_db()


@app.errorhandler(ValidationError)
def handle_validation_error(err):
    return jsonify({"error": err.message}), err.status_code


@app.errorhandler(413)
def handle_too_large(err):
    return jsonify({"error": "File too large."}), 413


@app.errorhandler(Exception)
def handle_unexpected(err):
    traceback.print_exc()
    return jsonify({"error": "Internal analysis error. Please try again."}), 500


# one heavy job at a time keeps memory predictable; other requests still respond
_heavy_work = threading.Lock()


# uploads are expensive on a tiny server: cap them per visitor
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MINUTE", 12))
_recent = defaultdict(deque)
_recent_lock = threading.Lock()


@app.before_request
def _limit_uploads():
    if request.method != "POST":
        return None
    # behind Render's proxy the visitor's address is in this header
    visitor = request.headers.get("X-Forwarded-For", request.remote_addr or "").split(",")[0].strip()
    now = time.monotonic()
    with _recent_lock:
        if len(_recent) > 1000:  # bound memory
            _recent.clear()
        hits = _recent[visitor]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= RATE_LIMIT:
            return jsonify({"error": "Too many requests. Please wait a minute."}), 429
        hits.append(now)
    return None


def _client_id():
    # random per-browser ID sent by the frontend, so visitors only see their own
    # history. This is separation for a demo, not authentication.
    return request.headers.get("X-Client-ID", "")[:64]


def _get_owned_analysis(analysis_id):
    analysis = history_service.get_analysis(analysis_id, owner=_client_id())
    if not analysis:
        raise ValidationError("Analysis ID not found.", 404)
    return analysis


def _read_and_validate_upload():
    if "image" not in request.files:
        raise ValidationError("No image file provided.", 400)
    file = request.files["image"]
    if not file or file.filename == "":
        raise ValidationError("No image file provided.", 400)

    filename = secure_filename(file.filename)
    validate_extension(filename)
    validate_mimetype(file.mimetype)

    data = file.read()
    validate_size(data)
    validate_signature(data)

    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise ValidationError(
                f"Image resolution is too large (limit {MAX_IMAGE_PIXELS // 1_000_000} MP).", 413
            )
        img.load()  # decode fully so broken files fail here
    except ValidationError:
        raise
    except Exception:
        raise ValidationError("Invalid or corrupted image file.", 400)

    return data, filename


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "classes": model_service.CLASSES,
        "device": str(model_service.DEVICE),
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    data, filename = _read_and_validate_upload()
    normalize_domain = request.form.get("normalize_domain", "false").lower() == "true"
    original_img = Image.open(io.BytesIO(data)).convert("RGB")
    with _heavy_work:
        result = model_service.predict(original_img, normalize_domain=normalize_domain)
    return jsonify({
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "heatmap": result["heatmap_b64"],
        "domain_normalized": result["domain_normalized"],
    })


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data, filename = _read_and_validate_upload()
    normalize_domain = request.form.get("normalize_domain", "false").lower() == "true"
    with _heavy_work:
        result = analysis_service.run_full_analysis(data, filename, normalize_domain=normalize_domain)
    history_service.save_analysis(result, owner=_client_id())
    analysis_service.prune_storage()

    response = {k: v for k, v in result.items() if k != "artifacts"}
    return jsonify(response)


@app.route("/api/robustness", methods=["POST"])
def robustness():
    data, _ = _read_and_validate_upload()
    with _heavy_work:
        return jsonify(robustness_service.stress_test(Image.open(io.BytesIO(data))))


@app.route("/api/report", methods=["POST"])
def create_report():
    analysis_id = request.form.get("analysis_id")

    if analysis_id:
        analysis = _get_owned_analysis(analysis_id)
        if not os.path.exists(analysis["artifacts"]["original_path"]):
            raise ValidationError("Stored artifacts for this analysis are no longer available.", 404)
    else:
        data, filename = _read_and_validate_upload()
        with _heavy_work:
            analysis = analysis_service.run_full_analysis(data, filename)
        history_service.save_analysis(analysis, owner=_client_id())
        analysis_service.prune_storage()

    with _heavy_work:
        pdf_path = report_service.generate_report(analysis)
    history_service.mark_report_available(analysis["analysis_id"])

    return send_file(
        pdf_path,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f'{analysis["analysis_id"]}.pdf',
    )


@app.route("/api/report/<analysis_id>", methods=["GET"])
def get_report(analysis_id):
    analysis = _get_owned_analysis(analysis_id)

    pdf_path = os.path.join(REPORTS_DIR, f"{analysis_id}.pdf")
    if not os.path.exists(pdf_path):
        if not os.path.exists(analysis["artifacts"]["original_path"]):
            raise ValidationError("Stored artifacts for this analysis are no longer available.", 404)
        with _heavy_work:
            pdf_path = report_service.generate_report(analysis)
        history_service.mark_report_available(analysis_id)

    return send_file(
        pdf_path,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"{analysis_id}.pdf",
    )


@app.route("/api/history", methods=["GET"])
def get_history():
    prediction_filter = request.args.get("prediction")
    search = request.args.get("search")
    limit = int(request.args.get("limit", 200))
    return jsonify(history_service.list_history(limit=limit, prediction_filter=prediction_filter, search=search, owner=_client_id()))


@app.route("/api/history/<analysis_id>", methods=["GET"])
def get_history_item(analysis_id):
    analysis = _get_owned_analysis(analysis_id)
    response = {k: v for k, v in analysis.items() if k != "artifacts"}
    return jsonify(response)


@app.route("/api/history/<analysis_id>", methods=["DELETE"])
def delete_history_item(analysis_id):
    deleted = history_service.delete_analysis(analysis_id, owner=_client_id())
    if not deleted:
        raise ValidationError("Analysis ID not found.", 404)
    analysis_service.remove_files(analysis_id)
    return jsonify({"deleted": True, "analysis_id": analysis_id})


@app.route("/api/dashboard", methods=["GET"])
def dashboard():
    return jsonify(history_service.dashboard_stats(owner=_client_id()))


@app.route("/api/model-info", methods=["GET"])
def model_info():
    return jsonify({
        **MODEL_INFO,
        "classes": model_service.CLASSES,
        "device": str(model_service.DEVICE),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
