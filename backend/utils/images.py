from PIL import Image


def as_rgb(img: Image.Image) -> Image.Image:
    """RGB version of img, without duplicating a large image that already is RGB."""
    return img if img.mode == "RGB" else img.convert("RGB")
