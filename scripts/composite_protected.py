#!/usr/bin/env python3
"""Blend aligned PNGs with a protection mask. White keeps the base."""

import argparse

from PIL import Image

from protection_io import open_png, require_hard_mask, save_png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("generated")
    parser.add_argument("mask")
    parser.add_argument("-o", "--output", default="protected_composite.png")
    args = parser.parse_args()

    try:
        base = open_png(args.base)
        generated = open_png(args.generated)
        mask = open_png(args.mask, mask=True)
        if base.size != generated.size or base.size != mask.size:
            raise ValueError(
                f"Image dimensions differ: base={base.size}, "
                f"generated={generated.size}, mask={mask.size}. Align explicitly first."
            )
        require_hard_mask(mask)
        save_png(Image.composite(base, generated, mask), args.output)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.exit(1, f"FAIL: {error}\n")

    print(f"Saved {args.output}. White keeps base, black takes generated, gray blends.")


if __name__ == "__main__":
    main()
