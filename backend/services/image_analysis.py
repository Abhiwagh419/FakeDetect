import numpy as np
from PIL import Image

from utils.images import as_rgb


def get_image_info(img: Image.Image, filename: str, file_size: int, pil_format: str | None):
    width, height = img.size
    aspect = width / height if height else 0
    return {
        "filename": filename,
        "format": pil_format or "UNKNOWN",
        "mime_type": _format_to_mime(pil_format),
        "file_size_bytes": file_size,
        "file_size_readable": _human_size(file_size),
        "width": width,
        "height": height,
        "aspect_ratio": round(aspect, 4),
        "aspect_ratio_readable": _aspect_ratio_readable(width, height),
        "megapixels": round((width * height) / 1_000_000, 2),
        "color_mode": img.mode,
        "channels": len(img.getbands()),
        "progressive_jpeg": bool(getattr(img, "info", {}).get("progressive", False))
        if pil_format == "JPEG" else None,
    }


def _format_to_mime(pil_format):
    mapping = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
    return mapping.get(pil_format, "application/octet-stream")


def _human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} {unit}"
        size /= 1024
    return f"{size:.2f} GB"


def _aspect_ratio_readable(width, height):
    from math import gcd
    g = gcd(width, height) or 1
    return f"{width // g}:{height // g}"


# Large photos are processed a strip at a time. Building full-size float
# arrays needed several hundred MB, which does not fit on a 512 MB server.
_STRIP_ROWS = 256


def _strips(img: Image.Image):
    for top in range(0, img.height, _STRIP_ROWS):
        yield top, min(top + _STRIP_ROWS, img.height)


def compute_statistics(img: Image.Image):
    rgb = as_rgb(img)
    gray = rgb.convert("L")
    levels = np.arange(256, dtype=np.float64)

    gray_counts = np.array(gray.histogram(), dtype=np.float64)
    pixels = gray_counts.sum()
    brightness_mean = float((gray_counts * levels).sum() / pixels)
    brightness_pct = round(brightness_mean / 255 * 100, 1)

    contrast_std = float(np.sqrt((gray_counts * (levels - brightness_mean) ** 2).sum() / pixels))
    contrast_pct = round(min(contrast_std / 127.5 * 100, 100), 1)

    # sharpness = variance of the laplacian, noise = std of (image - 3x3 mean blur)
    sharpness_variance, noise_estimate = _sharpness_and_noise(gray)
    sharpness_pct = round(min(sharpness_variance / 1500 * 100, 100), 1)
    noise_pct = round(min(noise_estimate / 20 * 100, 100), 1)

    rgb_counts = np.array(rgb.histogram(), dtype=np.float64).reshape(3, 256)
    avg_rgb = (rgb_counts * levels).sum(axis=1) / pixels
    extrema = rgb.getextrema()

    return {
        "brightness": {
            "mean_luminance_0_255": round(brightness_mean, 2),
            "display_percent": brightness_pct,
            "label": "Direct measurement (mean luminance)",
        },
        "contrast": {
            "std_luminance_0_255": round(contrast_std, 2),
            "display_percent": contrast_pct,
            "label": "Direct measurement (luminance standard deviation)",
        },
        "sharpness": {
            "laplacian_variance": round(sharpness_variance, 2),
            "display_percent": sharpness_pct,
            "label": "Heuristic estimate (Laplacian variance focus measure)",
        },
        "noise": {
            "residual_std": round(noise_estimate, 3),
            "display_percent": noise_pct,
            "label": "Heuristic estimate (high-frequency residual after smoothing)",
        },
        "average_rgb": {
            "r": round(float(avg_rgb[0]), 2),
            "g": round(float(avg_rgb[1]), 2),
            "b": round(float(avg_rgb[2]), 2),
        },
        "pixel_range": {
            "min": int(min(low for low, _ in extrema)),
            "max": int(max(high for _, high in extrema)),
        },
    }


def _sharpness_and_noise(gray: Image.Image):
    w, h = gray.size
    totals = np.zeros((2, 2), dtype=np.float64)  # [laplacian, residual] x [sum, sum of squares]
    for top, bottom in _strips(gray):
        first, last = max(top - 1, 0), min(bottom + 1, h)
        block = np.asarray(gray.crop((0, first, w, last)), dtype=np.float32)
        # repeat edge pixels only at the real image border
        block = np.pad(block, ((1 if top == 0 else 0, 1 if bottom == h else 0), (1, 1)), mode="edge")
        centre = block[1:-1, 1:-1]

        lap = block[:-2, 1:-1] + block[2:, 1:-1] + block[1:-1, :-2] + block[1:-1, 2:] - 4 * centre
        box = np.zeros_like(centre)
        for dy in range(3):
            for dx in range(3):
                box += block[dy:dy + centre.shape[0], dx:dx + w]
        residual = centre - box / 9.0

        for i, values in enumerate((lap, residual)):
            totals[i, 0] += values.sum(dtype=np.float64)
            totals[i, 1] += np.square(values, dtype=np.float64).sum()

    mean = totals[:, 0] / (w * h)
    variance = np.maximum(totals[:, 1] / (w * h) - mean ** 2, 0)
    return float(variance[0]), float(np.sqrt(variance[1]))


def compute_histogram(img: Image.Image, bins: int = 32):
    rgb = as_rgb(img)
    rgb_counts = np.array(rgb.histogram()).reshape(3, 256)
    gray_counts = np.array(rgb.convert("L").histogram())

    def hist_for(level_counts):
        counts, _ = np.histogram(np.arange(256), bins=bins, range=(0, 255), weights=level_counts)
        return counts.astype(int).tolist()

    return {
        "bins": bins,
        "r": hist_for(rgb_counts[0]),
        "g": hist_for(rgb_counts[1]),
        "b": hist_for(rgb_counts[2]),
        "luminance": hist_for(gray_counts),
        "dominant_colors": _dominant_colors(rgb),
    }


def _dominant_colors(img: Image.Image, k: int = 5):
    # 8 levels per channel = 512 possible colours
    totals = np.zeros(512, dtype=np.int64)
    for top, bottom in _strips(img):
        q = np.asarray(img.crop((0, top, img.width, bottom)), dtype=np.uint16) >> 5
        index = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
        totals += np.bincount(index.ravel(), minlength=512)

    used = np.flatnonzero(totals)
    counts = totals[used]
    order = np.argsort(-counts)[:k]
    total = counts.sum()
    result = []
    for idx in order:
        i = int(used[idx])
        c = ((i >> 6) * 32, ((i >> 3) & 7) * 32, (i & 7) * 32)
        result.append({
            "hex": "#{:02x}{:02x}{:02x}".format(*c),
            "percent": round(float(counts[idx]) / total * 100, 2),
        })
    return result
