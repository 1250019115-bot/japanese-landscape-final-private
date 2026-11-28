#!/usr/bin/env python3
"""Revalidate a protected work PNG and export a checked 3840×2160 composite."""

import argparse

from PIL import Image

from canvas_transform import (
    CANVASES, apply_canvas, load_record, read_json, require_source, save_with_record,
)
from make_protection_mask import make_canvas_mask
from protection_io import open_png
from validate_output import protection_stats, require_unchanged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Original source PNG")
    parser.add_argument("work", help="Protected PNG on the standard work canvas")
    parser.add_argument("--transform", required=True)
    parser.add_argument("--regions", required=True, help="Project-specific protection polygons")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--record", required=True, help="New export report JSON")
    args = parser.parse_args()

    try:
        record = load_record(args.transform)
        config = read_json(args.regions)
        original = open_png(args.base)
        require_source(record, args.base, original)
        work = open_png(args.work)
        if work.size != CANVASES["work"]:
            raise ValueError(f"Work dimensions must be {CANVASES['work']}: {work.size}")
        work_base = apply_canvas(original, record, "work")
        work_mask = make_canvas_mask(original, config, record, "work")
        require_unchanged(protection_stats(work_base, work, work_mask))

        final_base = apply_canvas(original, record, "final")
        final_mask = make_canvas_mask(original, config, record, "final")
        # The whole work canvas is already 16:9, including padding, so this is uniform 2×.
        enlarged = work.resize(CANVASES["final"], Image.Resampling.BICUBIC)
        result = Image.composite(final_base, enlarged, final_mask)
        stats = protection_stats(final_base, result, final_mask)
        require_unchanged(stats)
        save_with_record(result, args.output, {
            "view": record["view"],
            "source_sha256": record["source_sha256"],
            "work_size": list(work.size),
            "output_size": list(result.size),
            "work_upscaled": True,
            "work_scale": 2,
            "native_4k_generated": False,
            "hard_protection": stats,
        }, args.record)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.exit(1, f"FAIL: {error}\n")

    print(f"Saved {args.output}: 3840x2160 PNG; work image upscaled 2x; hard protection PASS")


if __name__ == "__main__":
    main()
