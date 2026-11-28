"""Evaluate complete projected assets against per-layer scene permissions."""

from collections.abc import Mapping

import numpy as np


def projection_footprint(alpha: np.ndarray, xy: tuple[int, int],
                         shape: tuple[int, int]) -> tuple[np.ndarray, int]:
    """Map every nonzero Alpha pixel; report how many fall off the canvas."""
    if alpha.ndim != 2:
        raise ValueError("Expected a two-dimensional Alpha plane")
    y, x = np.nonzero(alpha)
    x, y = x + xy[0], y + xy[1]
    inside = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
    footprint = np.zeros(shape, dtype=bool)
    footprint[y[inside], x[inside]] = True
    return footprint, int((~inside).sum())


def assess_projection(
    parts: Mapping[str, tuple[np.ndarray, tuple[int, int]]],
    permits: Mapping[str, np.ndarray],
) -> dict[str, dict[str, int]]:
    """Check each part's entire projection against its own permission mask."""
    if not parts or parts.keys() != permits.keys():
        raise ValueError("Provide one permission mask for each projection part")
    shape = next(iter(permits.values())).shape
    if len(shape) != 2 or any(m.shape != shape or m.dtype != bool for m in permits.values()):
        raise ValueError("Expected boolean permission masks on the same canvas")
    checks = {}
    for name, (alpha, xy) in parts.items():
        footprint, outside = projection_footprint(alpha, xy, shape)
        if not footprint.any() and not outside:
            raise ValueError(f"Empty projection part: {name}")
        checks[name] = {
            "off_canvas_px": outside,
            "outside_permission_px": int((footprint & ~permits[name]).sum()),
        }
    return checks
