import io
import os
import shutil
from datetime import datetime, timezone

from PIL import Image

from config import MODEL_INFO, ARTIFACTS_DIR, REPORTS_DIR, MAX_STORED_ANALYSES, MAX_PREVIEW_SIDE
from services import model_service, image_analysis, metadata_service, forensic_service
from utils.images import as_rgb
from utils.hashing import sha256_bytes, md5_bytes, generate_analysis_id


def run_full_analysis(file_bytes: bytes, filename: str, normalize_domain: bool = False):
    analysis_id = generate_analysis_id()

    original_img = Image.open(io.BytesIO(file_bytes))
    pil_format = original_img.format
    original_img.load()
    rgb_img = as_rgb(original_img)

    pred = model_service.predict(rgb_img, normalize_domain=normalize_domain)

    info = image_analysis.get_image_info(original_img, filename, len(file_bytes), pil_format)
    stats = image_analysis.compute_statistics(rgb_img)
    histogram = image_analysis.compute_histogram(rgb_img)

    exif = metadata_service.extract_exif(original_img)

    sha256 = sha256_bytes(file_bytes)
    md5 = md5_bytes(file_bytes)

    jpeg_info = forensic_service.jpeg_forensics(original_img, pil_format, file_bytes)
    ela = None
    if pil_format == "JPEG":
        ela = forensic_service.error_level_analysis(rgb_img)

    timestamp = datetime.now(timezone.utc).isoformat()

    artifact_dir = os.path.join(ARTIFACTS_DIR, analysis_id)
    os.makedirs(artifact_dir, exist_ok=True)
    original_path = os.path.join(artifact_dir, "original.png")
    gradcam_path = os.path.join(artifact_dir, "gradcam.png")
    # only used in the PDF; resize() avoids copying the full image first
    scale = min(1.0, MAX_PREVIEW_SIDE / max(rgb_img.size))
    preview = rgb_img if scale == 1.0 else rgb_img.resize(
        (max(1, round(rgb_img.width * scale)), max(1, round(rgb_img.height * scale))))
    preview.save(original_path, format="PNG")
    pred["heatmap_img"].save(gradcam_path, format="PNG")

    fake_prob = pred["probabilities"].get("FAKE", 0.0)
    real_prob = pred["probabilities"].get("REAL", 0.0)

    result = {
        "analysis_id": analysis_id,
        "filename": filename,
        "timestamp": timestamp,
        "prediction": pred["prediction"],
        "confidence": pred["confidence"],
        "fake_probability": fake_prob,
        "real_probability": real_prob,
        "model_confidence_tier": _confidence_tier(pred["confidence"]),
        "domain_normalized": normalize_domain,
        "image": info,
        "statistics": stats,
        "histogram": histogram,
        "metadata": exif,
        "hash": {"sha256": sha256, "md5": md5},
        "jpeg_forensics": jpeg_info,
        "ela": ela,
        "gradcam": {
            "image_b64": pred["heatmap_b64"],
            "note": (
                "Grad-CAM highlights spatial regions that contributed more strongly "
                "to the CNN's decision. It is an interpretability aid and is not "
                "independent proof of image manipulation."
            ),
        },
        "model": {
            "architecture": MODEL_INFO["architecture"],
            "dataset": MODEL_INFO["dataset"],
            "test_accuracy": MODEL_INFO["test_accuracy"],
            "best_validation_accuracy": MODEL_INFO["best_val_accuracy"],
        },
        "artifacts": {
            "original_path": original_path,
            "gradcam_path": gradcam_path,
        },
    }
    return result


def remove_files(analysis_id: str):
    """Delete the stored images and PDF for one analysis."""
    shutil.rmtree(os.path.join(ARTIFACTS_DIR, analysis_id), ignore_errors=True)
    try:
        os.remove(os.path.join(REPORTS_DIR, f"{analysis_id}.pdf"))
    except FileNotFoundError:
        pass


def prune_storage(keep: int = MAX_STORED_ANALYSES):
    """Keep files for only the newest `keep` analyses (0 = keep all)."""
    if keep <= 0:
        return
    folders = sorted(
        (e for e in os.scandir(ARTIFACTS_DIR) if e.is_dir()),
        key=lambda e: e.stat().st_mtime,
        reverse=True,
    )
    for entry in folders[keep:]:
        remove_files(entry.name)


def _confidence_tier(confidence_pct: float) -> str:
    if confidence_pct >= 90:
        return "HIGH_MODEL_CONFIDENCE"
    if confidence_pct >= 70:
        return "MODERATE_MODEL_CONFIDENCE"
    return "LOWER_MODEL_CONFIDENCE"
