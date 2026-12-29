"""Pure mathematical helpers for 4D rotation and 3D projection."""
from __future__ import annotations
import math
from typing import Iterable


def rotate_4d(point: Iterable[float], angle: float, plane: str = "xw") -> tuple[float, float, float, float]:
    values = tuple(float(v) for v in point)
    if len(values) != 4 or not all(math.isfinite(v) for v in values): raise ValueError("point must contain four finite coordinates")
    if not math.isfinite(angle): raise ValueError("angle must be finite")
    axes = {"xy": (0, 1), "xz": (0, 2), "xw": (0, 3), "yz": (1, 2), "yw": (1, 3), "zw": (2, 3)}
    if plane not in axes: raise ValueError("plane must be one of xy, xz, xw, yz, yw or zw")
    a, b = axes[plane]; result = list(values); cosine, sine = math.cos(angle), math.sin(angle)
    result[a] = values[a] * cosine - values[b] * sine
    result[b] = values[a] * sine + values[b] * cosine
    return tuple(result)


def project_4d_to_3d(point: Iterable[float], distance: float = 4.0) -> tuple[float, float, float]:
    values = tuple(float(v) for v in point)
    if len(values) != 4 or not all(math.isfinite(v) for v in values): raise ValueError("point must contain four finite coordinates")
    if not math.isfinite(distance) or distance <= 0: raise ValueError("distance must be finite and positive")
    denominator = distance - values[3]
    if denominator <= 1e-9: raise ValueError("point lies on or beyond the projection plane")
    scale = distance / denominator
    return values[0] * scale, values[1] * scale, values[2] * scale
