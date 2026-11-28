#!/usr/bin/env python3
"""Place an aligned PNG on a standard canvas using uniform scale and white padding."""

import argparse
import json

from PIL import Image

from canvas_transform import (
    CANVASES, VIEWS, apply_canvas, create_record, load_record, require_source,
    save_with_record,
)
from protection_io import open_png, save_png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    binding = parser.add_mutually_exclusive_group(required=True)
    binding.add_argument("--view", choices=VIEWS, help="Bind a transform to this source PNG")
    binding.add_argument("--transform", help="Reuse a bound transform")
    parser.add_argument("--layer", choices=("base", "generated", "mask"), default="base")
    parser.add_argument("--canvas", choices=CANVASES, default="work")
    parser.add_argument("-o", "--output")
    parser.add_argument("--record", help="New JSON transform path when binding")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.view and args.layer != "base":
        parser.error("Bind from the original base PNG before transforming other layers")
    if args.transform and args.record:
        parser.error("--record is only used when binding a new transform with --view")
    if not args.preview and (not args.output or (args.view and not args.record)):
        parser.error("Writing requires --output and, when binding, --record")

    try:
        image = open_png(args.image, mask=args.layer == "mask")
        if args.view:
            record = create_record(args.view, args.image, image.size)
        else:
            record = load_record(args.transform)
            if args.layer == "base":
                require_source(record, args.image, image)
            if list(image.size) != record["source_size"]:
                raise ValueError(f"Layer dimensions differ from transform source: {image.size}")
        if args.preview:
            print(json.dumps(record, indent=2))
            return
        result = apply_canvas(image, record, args.canvas, mask=args.layer == "mask")
        if args.record:
            save_with_record(result, args.output, record, args.record)
        else:
            save_png(result, args.output)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.exit(1, f"FAIL: {error}\n")


if __name__ == "__main__":
    main()
