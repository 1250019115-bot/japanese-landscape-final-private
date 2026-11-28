#!/usr/bin/env python3
"""Validate aligned PNGs and exact RGBA equality in the white mask region."""

import argparse

import numpy as np
from PIL import Image

from protection_io import open_png, require_hard_mask


def protection_stats(base, result, mask):
    if base.size != result.size or base.size != mask.size:
        raise ValueError(
            f"Image dimensions differ: base={base.size}, "
            f"result={result.size}, mask={mask.size}"
        )
    require_hard_mask(mask)
    levels = np.asarray(mask)
    hard = levels == 255
    transition = (levels > 0) & ~hard
    changed = np.any(np.asarray(base) != np.asarray(result), axis=2)
    changed_protected = np.count_nonzero(changed & hard)
    return {
        "protected_pixels": int(np.count_nonzero(hard)),
        "transition_pixels": int(np.count_nonzero(transition)),
        "changed_protected_pixels": int(changed_protected),
    }


def require_unchanged(stats):
    if stats["changed_protected_pixels"]:
        raise ValueError("protected_pixel_check=FAIL: hard-protected RGBA pixels changed")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("result")
    parser.add_argument("--mask", required=True)
    args = parser.parse_args()

    try:
        base = open_png(args.base)
        result = open_png(args.result)
        mask = open_png(args.mask, mask=True)
        stats = protection_stats(base, result, mask)
        print(f"result_size={result.width}x{result.height}; format=PNG; "
              f"target_4k={result.size == (3840, 2160)}")
        print("; ".join(f"{key}={value}" for key, value in stats.items()))
        require_unchanged(stats)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.exit(1, f"FAIL: {error}\n")

    print("protected_pixel_check=PASS")


if __name__ == "__main__":
    main()
