#!/usr/bin/env python3
"""Create a binary PNG protection mask from manually marked polygons."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from canvas_transform import CANVASES, apply_canvas, load_record, read_json, require_source
from protection_io import open_png, require_hard_mask, save_png


def make_mask(size, config):
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON object for the protection configuration")
    if config.get("example_only"):
        raise ValueError("Example coordinates cannot be used as a project protection mask")
    if config.get("coordinate_system", "normalized_0_to_1_origin_top_left") != (
        "normalized_0_to_1_origin_top_left"
    ):
        raise ValueError("Expected normalized coordinates with origin at the top left")
    regions = config.get("regions")
    if not isinstance(regions, list) or not regions:
        raise ValueError("Mark at least one real protection polygon in regions")

    width, height = size
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("Each region must be an object")
        points = region.get("points")
        geometry = region.get("geometry", "polygon")
        minimum_points = {"polygon": 3, "stroke": 2}.get(geometry)
        if minimum_points is None:
            raise ValueError("Region geometry must be polygon or stroke")
        if not isinstance(points, list) or len(points) < minimum_points:
            raise ValueError(f"Each {geometry} region needs at least {minimum_points} points")
        polygon = []
        for point in points:
            if not isinstance(point, list) or len(point) != 2 or not all(
                type(value) in (int, float) and 0 <= value <= 1 for value in point
            ):
                raise ValueError("Each point must contain two normalized numbers in 0..1")
            x, y = point
            polygon.append((round(x * (width - 1)), round(y * (height - 1))))
        if len(set(polygon)) < minimum_points:
            raise ValueError(f"Region must cover at least {minimum_points} distinct pixel coordinates")
        if geometry == "stroke":
            width_px = region.get("source_width_px")
            if type(width_px) is not int or not 1 <= width_px <= max(size):
                raise ValueError("Stroke width must be a positive source pixel count")
            draw.line(polygon, fill=255, width=width_px, joint="curve")
        else:
            draw.polygon(polygon, fill=255)
    require_hard_mask(mask)
    return mask


def make_canvas_mask(base, config, record, stage):
    if config.get("view") != record["view"]:
        raise ValueError("Protection config view does not match the transform")
    mask = apply_canvas(make_mask(base.size, config), record, stage, mask=True)
    require_hard_mask(mask)
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_image")
    parser.add_argument("config", type=Path)
    parser.add_argument("-o", "--output", default="protection_mask.png")
    parser.add_argument("--transform", help="Bound transform for the original base PNG")
    parser.add_argument("--canvas", choices=CANVASES)
    args = parser.parse_args()
    if args.canvas and not args.transform:
        parser.error("--canvas requires --transform")

    try:
        if args.config.name.endswith(".example.json"):
            raise ValueError("Use a project-specific config with manually marked coordinates")
        base = open_png(args.base_image)
        config = read_json(args.config)
        if args.transform:
            record = load_record(args.transform)
            require_source(record, args.base_image, base)
            mask = make_canvas_mask(base, config, record, args.canvas or "work")
        else:
            mask = make_mask(base.size, config)
        save_png(mask, args.output)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.exit(1, f"FAIL: {error}\n")

    print(f"Saved {args.output}. Inspect white hard-protected regions before compositing.")


if __name__ == "__main__":
    main()
