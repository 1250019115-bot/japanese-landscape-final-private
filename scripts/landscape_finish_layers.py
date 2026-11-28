"""Permission-aware image assembly shared by landscape drawing types."""

from collections.abc import Mapping

import numpy as np
from PIL import Image

from landscape_layer_gate import assess_projection, projection_footprint


def alpha_part(image: Image.Image, xy: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    if image.mode != "RGBA":
        raise ValueError("Expected an RGBA compositing layer")
    return np.array(image.getchannel("A")), xy


def projection_passes(parts: Mapping, permits: Mapping) -> bool:
    result = assess_projection(parts, permits)
    return not any(value for component in result.values() for value in component.values())


def composite_checked(canvas: Image.Image, kind: str, image: Image.Image,
                      xy: tuple[int, int], permit: np.ndarray) -> np.ndarray:
    """Apply an asset only when its full Alpha projection is authorized."""
    item = alpha_part(image, xy)
    bounds = assess_projection({kind: item}, {kind: permit})[kind]
    if any(bounds.values()):
        raise ValueError(f"{kind} is outside the layer permission: {bounds}")
    canvas.alpha_composite(image, xy)
    footprint, _ = projection_footprint(*item, permit.shape)
    return footprint


def approved_union(named_masks: Mapping[str, np.ndarray], protection: np.ndarray) -> np.ndarray:
    """Combine explicit permissions without treating a protected pixel as editable."""
    if not named_masks or any(m.shape != protection.shape for m in named_masks.values()):
        raise ValueError("Each permission layer needs the protection canvas shape")
    return np.logical_or.reduce(list(named_masks.values())) & ~protection
