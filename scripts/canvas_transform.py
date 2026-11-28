"""A shared, centered contain transform in pixel-edge coordinates."""

import hashlib
import json
from pathlib import Path

from PIL import Image

from protection_io import save_png

CANVASES = {"work": (1920, 1080), "final": (3840, 2160)}
VIEWS = ("plan", "section", "axo")


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def source_digest(path):
    with Path(path).open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fit_parameters(source, target):
    width, height = source
    target_width, target_height = target
    scale = min(target_width / width, target_height / height)
    return {
        "size": list(target),
        "scale": scale,
        "offset": [max(0, (target_width - width * scale) / 2),
                   max(0, (target_height - height * scale) / 2)],
    }


def create_record(view, path, size):
    return {
        "version": 1,
        "status": "ready",
        "view": view,
        "method": "centered_contain",
        "coordinate_system": "pixel_edges_top_left",
        "padding_rgba": [255, 255, 255, 255],
        "source_sha256": source_digest(path),
        "source_size": list(size),
        "canvases": {name: fit_parameters(size, target) for name, target in CANVASES.items()},
    }


def load_record(path):
    record = read_json(path)
    if record.get("status") != "ready":
        raise ValueError("Transform is not bound to a source PNG")
    size = record.get("source_size")
    if not isinstance(size, list) or len(size) != 2 or any(
        type(value) is not int or value <= 0 for value in size
    ):
        raise ValueError("Invalid source size in transform")
    expected = {name: fit_parameters(size, target) for name, target in CANVASES.items()}
    if (
        record.get("version") != 1
        or record.get("view") not in VIEWS
        or record.get("method") != "centered_contain"
        or record.get("coordinate_system") != "pixel_edges_top_left"
        or record.get("padding_rgba") != [255, 255, 255, 255]
        or record.get("canvases") != expected
    ):
        raise ValueError("Transform must use the canonical centered uniform scale and canvas")
    return record


def require_source(record, path, image):
    if list(image.size) != record["source_size"]:
        raise ValueError(f"Source dimensions differ from transform: {image.size}")
    if source_digest(path) != record.get("source_sha256"):
        raise ValueError("Source PNG does not match the transform fingerprint")


def apply_canvas(image, record, stage, *, mask=False):
    if list(image.size) != record["source_size"]:
        raise ValueError(f"Layer dimensions differ from transform source: {image.size}")
    parameters = record["canvases"][stage]
    scale = parameters["scale"]
    left, top = parameters["offset"]
    inverse = (1 / scale, 0, -left / scale, 0, 1 / scale, -top / scale)
    # Rasterization samples a common geometry. Nearest preserves hard mask values.
    return image.transform(
        tuple(parameters["size"]), Image.Transform.AFFINE, inverse,
        resample=Image.Resampling.NEAREST if mask else Image.Resampling.BICUBIC,
        fillcolor=0 if mask else tuple(record["padding_rgba"]),
    )


def save_with_record(image, output, record, record_path):
    output, record_path = Path(output), Path(record_path)
    if output.resolve() == record_path.resolve():
        raise ValueError("PNG and JSON output paths must differ")
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with record_path.open("x", encoding="utf-8") as stream:
        try:
            stream.write(payload)
            stream.flush()
            save_png(image, output)
        except Exception:
            record_path.unlink()
            raise
