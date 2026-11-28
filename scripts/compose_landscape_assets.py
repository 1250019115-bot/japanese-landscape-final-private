#!/usr/bin/env python3
"""Place transparent landscape PNGs inside the approved AXO work masks."""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

from canvas_transform import CANVASES, apply_canvas, load_record, read_json, require_source
from make_protection_mask import make_canvas_mask
from protection_io import open_png, save_png
from validate_output import protection_stats, require_unchanged

ROOT = Path(__file__).resolve().parents[1]


def load_work_masks(root, base, original, transform):
    config = read_json(root / "config/axo_regions.json")
    hard = open_png(root / "outputs/protected/axo_v23_work_mask.png", mask=True)
    effective = open_png(root / "outputs/protected/axo_v23_effective_edit_mask.png", mask=True)
    if any(mask.size != base.size for mask in (hard, effective)):
        raise ValueError("Both masks must match the work canvas")
    if any(any(mask.histogram()[1:255]) or mask.getextrema() != (0, 255)
           for mask in (hard, effective)):
        raise ValueError("Both masks must be binary and nonempty")
    if ImageChops.multiply(hard, effective).getbbox():
        raise ValueError("Effective edit mask intersects hard protection")
    expected = make_canvas_mask(original, config, transform, "work")
    if hard.tobytes() != expected.tobytes():
        raise ValueError("Hard mask differs from the approved AXO protection geometry")

    areas = {}
    for name in ("E01", "E02"):
        entries = [entry for entry in config["editable_regions"] if entry["name"] == name]
        if len(entries) != 1:
            raise ValueError(f"Expected exactly one confirmed polygon for {name}")
        polygon = make_canvas_mask(original, {**config, "regions": entries}, transform, "work")
        areas[name] = ImageChops.multiply(polygon, effective)
    if ImageChops.lighter(areas["E01"], areas["E02"]).tobytes() != effective.tobytes():
        raise ValueError("Effective mask contains pixels outside the approved polygons")
    return hard, effective, areas


def parse_layer(entry):
    if not isinstance(entry, dict):
        raise ValueError("Each asset must be an object")
    region, file = entry.get("region"), entry.get("file")
    position = entry.get("position_px")
    scale, angle = entry.get("scale", 1), entry.get("rotation_deg", 0)
    opacity, z = entry.get("opacity", 1), entry.get("z", 0)
    kind = entry.get("kind", "asset")
    if region not in ("E01", "E02") or kind not in ("asset", "shadow"):
        raise ValueError("Expected an E01/E02 region and asset/shadow layer kind")
    if not isinstance(file, str) or Path(file).name != file or Path(file).suffix.lower() != ".png":
        raise ValueError("Asset file must be a PNG filename within its region directory")
    if not isinstance(position, list) or len(position) != 2 or any(type(v) is not int for v in position):
        raise ValueError("position_px must contain two integer canvas coordinates")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (scale, angle, opacity)):
        raise ValueError("Scale, rotation and opacity must be finite numbers")
    if not 0 < scale or not 0 <= opacity <= 1 or type(z) is not int:
        raise ValueError("Expected scale > 0, opacity between 0 and 1, and integer z")
    return region, file, tuple(position), scale, angle % 360, opacity, z


def compose(base, areas, entries, asset_root):
    if not isinstance(entries, list) or not entries:
        raise ValueError("Placement config has no assets")
    layers = sorted(map(parse_layer, entries), key=lambda item: item[-1])
    result = base.copy()
    for region, file, position, scale, angle, opacity, _ in layers:
        asset = open_png(asset_root / region.lower() / file)
        low, high = asset.getchannel("A").getextrema()
        if low != 0 or high == 0:
            raise ValueError(f"Asset needs transparent background and visible content: {file}")
        size = tuple(max(1, round(length * scale)) for length in asset.size)
        if max(size) > 2 * max(base.size):
            raise ValueError(f"Scaled asset exceeds compositor size limit: {file}")
        asset = asset.resize(size, Image.Resampling.LANCZOS)
        if angle:
            asset = asset.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
        layer = Image.new("RGBA", base.size)
        layer.paste(asset, position)
        alpha = layer.getchannel("A").point([round(i * opacity) for i in range(256)])
        clipped = ImageChops.multiply(alpha, areas[region])
        if opacity and not clipped.getbbox():
            raise ValueError(f"No visible pixels from {file} land in {region}")
        layer.putalpha(clipped)
        result = Image.alpha_composite(result, layer)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/axo_v25_asset_placement.json")
    parser.add_argument("--asset-root", type=Path, default=ROOT / "outputs/assets/axo")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        placement = read_json(args.config)
        if placement.get("view") != "axo" or placement.get("canvas_size") != list(CANVASES["work"]):
            raise ValueError("Placement config must use the 1920×1080 AXO work canvas")
        source = ROOT / "inputs/axo_original_rhino.png"
        original = open_png(source)
        transform = load_record(ROOT / "config/axo_transform.json")
        require_source(transform, source, original)
        base = open_png(ROOT / "outputs/prepared/axo_v24_work_base.png")
        if base.size != CANVASES["work"] or base.tobytes() != apply_canvas(original, transform, "work").tobytes():
            raise ValueError("Work base differs from the bound Rhino source canvas")
        hard, effective, areas = load_work_masks(ROOT, base, original, transform)
        result = compose(base, areas, placement.get("assets"), args.asset_root)
        # Select original pixels explicitly so even hidden transparent RGBA values survive.
        outside = ImageChops.invert(effective)
        result = Image.composite(base, result, outside)
        require_unchanged(protection_stats(base, result, outside))
        require_unchanged(protection_stats(base, result, hard))
        save_png(result, args.output)
    except (OSError, ValueError, OverflowError, Image.DecompressionBombError) as error:
        parser.exit(1, f"FAIL: {error}\n")
    print(f"Saved {args.output} (1920×1080); outside-edit and hard-protection RGBA checks PASS")


if __name__ == "__main__":
    main()
