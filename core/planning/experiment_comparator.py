"""Read-only comparison of historical experiment telemetry."""
from __future__ import annotations

from statistics import median
from typing import Any, Iterable


_METRICS = {
    "duration_seconds": ("training_elapsed_seconds", "min"),
    "steps_per_second": ("steps_per_second", "max"),
    "ram_peak_bytes": ("process_rss_peak_bytes", "min"),
    "vram_peak_bytes": ("cuda_peak_allocated_bytes", "min"),
    "storage_consumed_bytes": ("storage_consumption_delta_bytes", "min"),
}


def _summarize(selected: list[dict[str, Any]], model_family: str | None) -> dict[str, Any]:
    grouped: dict[str, list[float]] = {key: [] for key in _METRICS}
    for item in selected:
        resources = item["resources"]
        for output_key, (source_key, _) in _METRICS.items():
            value = resources.get(source_key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                # Negative storage deltas mean free space increased; they are
                # not treated as consumed storage in a performance comparison.
                if output_key == "storage_consumed_bytes" and value < 0:
                    continue
                grouped[output_key].append(float(value))
    summary = {}
    for output_key, (_, preference) in _METRICS.items():
        values = grouped[output_key]
        summary[output_key] = {
            "sample_count": len(values),
            "median": median(values) if values else None,
            "best_observed": (min(values) if preference == "min" else max(values)) if values else None,
        }
    return {
        "model_family": model_family,
        "experiment_count": len(selected),
        "metrics": summary,
    }


def compare_experiments(records: Iterable[dict[str, Any]], model_family: str | None = None) -> dict[str, Any]:
    """Summarize compatible runs; unfiltered results are grouped by family."""
    valid = [
        item for item in records
        if isinstance(item, dict) and isinstance(item.get("resources"), dict)
    ]
    if model_family is not None:
        selected = [item for item in valid if item.get("model_family") == model_family]
        result = _summarize(selected, model_family)
        result["comparison_policy"] = "Only runs from the requested model family are compared."
        return result

    families: dict[str, list[dict[str, Any]]] = {}
    for item in valid:
        family = item.get("model_family")
        key = family if isinstance(family, str) and family else "unknown"
        families.setdefault(key, []).append(item)
    return {
        "model_family": None,
        "experiment_count": len(valid),
        "families": {family: _summarize(items, family) for family, items in sorted(families.items())},
        "comparison_policy": "Families are summarized independently; no cross-family ranking or pooled metric is produced.",
    }
