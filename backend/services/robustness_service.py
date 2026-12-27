"""Does the verdict survive everyday edits such as re-saving or resizing?"""
import io

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from services import model_service
from utils.images import as_rgb

MAX_SIDE = 1024  # keeps the test quick on a small server


def _jpeg(img, quality):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(buf)


def _resize(img, factor):
    return img.resize((max(1, int(img.width * factor)), max(1, int(img.height * factor))))


def _noise(img):
    pixels = np.asarray(img, dtype=np.float32)
    pixels = pixels + np.random.default_rng(0).normal(0, 8, pixels.shape)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def _crop(img):
    dx, dy = img.width // 10, img.height // 10
    return img.crop((dx, dy, img.width - dx, img.height - dy))


EDITS = [
    ("Re-saved as JPEG (70)", lambda i: _jpeg(i, 70)),
    ("Heavy JPEG (30)", lambda i: _jpeg(i, 30)),
    ("Half size", lambda i: _resize(i, 0.5)),
    ("Quarter size", lambda i: _resize(i, 0.25)),
    ("Slight blur", lambda i: i.filter(ImageFilter.GaussianBlur(1.5))),
    ("Added noise", _noise),
    ("Edges cropped", _crop),
    ("Mirrored", ImageOps.mirror),
]


def stress_test(img: Image.Image):
    base = as_rgb(img).copy()
    base.thumbnail((MAX_SIDE, MAX_SIDE))
    original = model_service.fake_probability(base)
    is_fake = original >= 50

    results = []
    for name, edit in EDITS:
        p = model_service.fake_probability(edit(base))
        results.append({"name": name, "fake_probability": p, "same_verdict": (p >= 50) == is_fake})

    return {
        "original_fake_probability": original,
        "verdict": "FAKE" if is_fake else "REAL",
        "stability": round(100 * sum(r["same_verdict"] for r in results) / len(results)),
        "edits": results,
    }
