"""Deterministic checkpoint comparison helpers."""

from __future__ import annotations

from math import isfinite


def is_better_checkpoint(
    candidate_primary: float,
    best_primary: float,
    candidate_secondary: float,
    best_secondary: float,
    *,
    primary_mode: str = "max",
    secondary_mode: str = "min",
) -> bool:
    """Compare checkpoints using a primary metric and deterministic tie-break."""
    if primary_mode not in {"min", "max"}:
        raise ValueError("primary_mode debe ser 'min' o 'max'.")
    if secondary_mode not in {"min", "max"}:
        raise ValueError("secondary_mode debe ser 'min' o 'max'.")

    try:
        candidate_primary = float(candidate_primary)
        candidate_secondary = float(candidate_secondary)
    except (TypeError, ValueError):
        return False
    if not isfinite(candidate_primary) or not isfinite(candidate_secondary):
        return False

    try:
        best_primary = float(best_primary)
        best_secondary = float(best_secondary)
    except (TypeError, ValueError):
        return True
    if not isfinite(best_primary):
        return True
    if not isfinite(best_secondary):
        return True

    if primary_mode == "max":
        if candidate_primary != best_primary:
            return candidate_primary > best_primary
    else:
        if candidate_primary != best_primary:
            return candidate_primary < best_primary

    if secondary_mode == "max":
        return candidate_secondary > best_secondary
    return candidate_secondary < best_secondary
