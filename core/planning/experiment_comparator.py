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


def compare_experiments(records: Iterable[dict[str, Any]], model_family: str | None = None) -> dict[str, Any]:
    """Summarize comparable runs without ranking incompatible model families."""
    selected = [
        item for item in records
        if isinstance(item, dict)
        and isinstance(item.get("resources"), dict)
        and (model_family is None or item.get("model_family") == model_family)
    ]
    grouped: dict[str, list[float]] = {key: [] for key in _METRICS}
    for item in selected:
        resources = item["resources"]
        for output_key, (source_key, _) in _METRICS.items():
            value = resources.get(source_key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                grouped[output_key].append(float(value))
        storage_delta = resources.get("storage_consumption_delta_bytes")
        if isinstance(storage_delta, (int, float)) and not isinstance(storage_delta, bool):
            grouped["storage_consumed_bytes"].append(float(storage_delta))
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
        "comparison_policy": "Only available measurements are summarized; no cross-family ranking is performed.",
    }
