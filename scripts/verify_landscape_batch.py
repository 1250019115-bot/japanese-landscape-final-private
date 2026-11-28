"""Shared Plan/Section/AXO primitives for authorization and RGBA verification."""

from pathlib import Path
import hashlib

import numpy as np
from PIL import Image


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_verified_png(path, digest, mode, size):
    if fingerprint(path) != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")
    with Image.open(path) as image:
        if (image.format, image.mode, image.size) != ("PNG", mode, size):
            raise ValueError(f"Unexpected PNG mode or canvas: {path}")
        return np.array(image)


def load_mask(record, size):
    mask = read_verified_png(record["path"], record["sha256"], "L", size)
    if np.any((mask != 0) & (mask != 255)):
        raise ValueError(f"Nonbinary mask: {record['path']}")
    selected = mask == 255
    if int(selected.sum()) != record["area_px"]:
        raise ValueError(f"Mask area mismatch: {record['path']}")
    return selected


def rgba_audit(base, candidate, scope, protected):
    """Count a changed pixel once, even when several channels differ."""
    if base.shape != candidate.shape or base.shape != (*scope.shape, 4):
        raise ValueError("RGBA and mask canvases differ")
    if any(mask.shape != scope.shape for mask in protected.values()):
        raise ValueError("Protection mask canvas differs")
    changed = np.any(base != candidate, axis=2)
    checks = {"outside_scope": int((changed & ~scope).sum())}
    checks.update({name: int((changed & mask).sum())
                   for name, mask in protected.items()})
    if any(checks.values()):
        raise ValueError(f"Protected pixels changed: {checks}")
    return int(changed.sum()), checks


def rank_anchors(parts, anchor_mask, search_scope):
    """Rank native-scale placements by escaped nonzero Alpha pixels.

    Each part is a binary Alpha footprint with an offset from the anchor.
    A placement is usable only if every part scores zero. No clipping.
    """
    candidates = []
    height, width = search_scope.shape
    for y, x in np.argwhere(anchor_mask):
        counts = {}
        for name, (alpha, dx, dy) in parts.items():
            py, px = np.nonzero(alpha)
            py, px = py + y + dy, px + x + dx
            valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
            inside = search_scope[py[valid], px[valid]].sum()
            counts[name] = int(len(px) - inside)
        candidates.append((int(x), int(y), counts))
    return sorted(candidates, key=lambda point: (sum(point[2].values()), point[1], point[0]))
