"""Shared PNG contract for the protection workflow."""

from pathlib import Path

from PIL import Image


def open_png(path, *, mask=False):
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"Expected PNG: {path} (found {image.format})")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"Expected a single-frame PNG: {path}")
        if mask and (image.mode not in ("1", "L") or "transparency" in image.info):
            raise ValueError(f"Expected a grayscale PNG mask without transparency: {path}")
        return image.convert("L" if mask else "RGBA")


def require_hard_mask(mask):
    if mask.getextrema()[1] != 255:
        raise ValueError("Mask has no hard-protected pixels (white, 255)")


def save_png(image, path):
    if Path(path).suffix.lower() != ".png":
        raise ValueError(f"Output filename must end in .png: {path}")
    with Path(path).open("xb") as output:
        image.save(output, format="PNG")
