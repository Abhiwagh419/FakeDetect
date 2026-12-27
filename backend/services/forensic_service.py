import io
import numpy as np
from PIL import Image, ImageChops

from config import MAX_PREVIEW_SIDE
from utils.images import as_rgb
from services.model_service import image_to_base64


def jpeg_forensics(img: Image.Image, pil_format: str, original_bytes: bytes):
    info = {
        "applicable": pil_format == "JPEG",
        "format": pil_format,
    }
    if pil_format != "JPEG":
        info["note"] = "JPEG-specific forensic checks are not applicable to this format."
        return info

    info["progressive_encoding"] = bool(img.info.get("progressive", False))
    quantization = getattr(img, "quantization", None)
    if quantization:
        # mean of the luma quantization table, rough proxy for jpeg quality
        luma_table = quantization.get(0)
        info["quantization_tables_present"] = True
        info["luma_quant_mean"] = round(float(np.mean(luma_table)), 2) if luma_table else None
    else:
        info["quantization_tables_present"] = False

    info["file_size_bytes"] = len(original_bytes)
    info["note"] = (
        "These are technical characteristics of the JPEG encoding and are not, "
        "by themselves, indicators of AI generation or manipulation."
    )
    return info


def error_level_analysis(img: Image.Image, quality: int = 90):
    rgb_img = as_rgb(img)

    buf = io.BytesIO()
    rgb_img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf)

    diff = ImageChops.difference(rgb_img, recompressed)
    del recompressed

    max_diff = max(high for _, high in diff.getextrema())
    scale = np.float32(255.0) / np.float32(max_diff) if max_diff > 0 else np.float32(1.0)
    # a lookup table amplifies the difference without a full-size float copy
    lut = np.clip(np.arange(256, dtype=np.float32) * scale, 0, 255).astype(np.uint8)
    ela_img = diff.point(lut.tolist() * 3)
    del diff
    ela_img.thumbnail((MAX_PREVIEW_SIDE, MAX_PREVIEW_SIDE))

    return {
        "image_b64": image_to_base64(ela_img),
        "recompression_quality": quality,
        "max_pixel_difference": float(max_diff),
        "note": (
            "Error Level Analysis visualization. ELA is a forensic visualization "
            "technique and may be affected by normal JPEG recompression and "
            "image-processing operations. It is not proof of manipulation."
        ),
    }
