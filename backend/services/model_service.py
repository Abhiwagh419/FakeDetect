import io
import base64
import json

import numpy as np
import onnxruntime as ort
from PIL import Image

from config import MODEL_PATH, MODEL_META_PATH, IMG_SIZE
from utils.images import as_rgb

# ONNX Runtime instead of PyTorch: same network, a fraction of the memory.
# Regenerate both files with tools/export_onnx.py after retraining.
with open(MODEL_META_PATH) as f:
    _meta = json.load(f)
CLASSES = _meta["classes"]
DEVICE = "cpu"
_FC_WEIGHTS = np.array(_meta["fc_weights"], dtype=np.float32)

_options = ort.SessionOptions()
_options.intra_op_num_threads = 1
_options.enable_cpu_mem_arena = False
session = ort.InferenceSession(MODEL_PATH, _options, providers=["CPUExecutionProvider"])

print(f"[model_service] Model loaded. Classes: {CLASSES}")

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(img: Image.Image) -> np.ndarray:
    # same steps as torchvision Resize + ToTensor + Normalize
    resized = as_rgb(img).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = np.asarray(resized, dtype=np.float32) / 255.0
    return ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]


# experimental: squeeze the image to 32x32 (CIFAKE's native size) and back up
CIFAKE_NATIVE_SIZE = 32


def domain_normalize(img: Image.Image) -> Image.Image:
    tiny = img.resize((CIFAKE_NATIVE_SIZE, CIFAKE_NATIVE_SIZE), Image.BICUBIC)
    return tiny.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)


def generate_gradcam(features, class_idx):
    # for average pooling followed by one linear layer, Grad-CAM's channel
    # weights equal the linear weights (up to a constant removed by scaling)
    cam = np.tensordot(_FC_WEIGHTS[class_idx], features, axes=1)
    cam = np.maximum(cam, 0)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    cam_img = Image.fromarray(np.uint8(cam * 255)).resize((IMG_SIZE, IMG_SIZE))
    return np.array(cam_img) / 255.0


def overlay_heatmap(original_img, cam, alpha=0.45):
    resized = as_rgb(original_img).resize((IMG_SIZE, IMG_SIZE))
    original_np = np.array(resized).astype(np.float32) / 255.0

    heatmap = np.zeros((*cam.shape, 3), dtype=np.float32)
    heatmap[..., 0] = cam
    heatmap[..., 1] = cam * 0.3
    heatmap[..., 2] = 1 - cam

    blended = (1 - alpha) * original_np + alpha * heatmap
    blended = np.clip(blended, 0, 1)
    return Image.fromarray(np.uint8(blended * 255))


def image_to_base64(img, fmt="PNG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def predict(original_img: Image.Image, normalize_domain: bool = False):
    model_input_img = domain_normalize(original_img) if normalize_domain else original_img

    logits, features = session.run(None, {"image": preprocess(model_input_img)})
    exp = np.exp(logits[0] - logits[0].max())
    probs = exp / exp.sum()
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])

    cam = generate_gradcam(features[0], pred_idx)
    heatmap_img = overlay_heatmap(original_img, cam)

    return {
        "prediction": CLASSES[pred_idx],
        "confidence": round(confidence * 100, 2),
        "probabilities": {CLASSES[i]: round(float(probs[i]) * 100, 2) for i in range(len(CLASSES))},
        "heatmap_b64": image_to_base64(heatmap_img),
        "heatmap_img": heatmap_img,
        "domain_normalized": normalize_domain,
    }


def fake_probability(img: Image.Image) -> float:
    """Prediction only (no heatmap), as a percentage."""
    logits = session.run(["logits"], {"image": preprocess(img)})[0][0]
    exp = np.exp(logits - logits.max())
    return round(float(exp[CLASSES.index("FAKE")] / exp.sum()) * 100, 2)
