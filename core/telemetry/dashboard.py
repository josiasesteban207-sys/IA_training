"""Framework-neutral read model for an experiment resource dashboard."""
from __future__ import annotations

from typing import Any

from core.telemetry.experiment_store import ExperimentTelemetryStore
from core.planning.experiment_comparator import compare_experiments


def build_resource_dashboard(store: ExperimentTelemetryStore, model_family: str | None = None) -> dict[str, Any]:
    """Build chart/table-ready dashboard data from persisted telemetry."""
    records = store.read_all()
    selected = [
        record for record in records
        if (model_family is None or record.get("model_family") == model_family)
        and isinstance(record.get("resources"), dict)
    ]
    timeline = []
    for record in selected:
        resources = record["resources"]
        timeline.append({
            "experiment_id": record.get("experiment_id"),
            "model_family": record.get("model_family"),
            "recorded_at": record.get("recorded_at"),
            "duration_seconds": resources.get("training_elapsed_seconds"),
            "cpu_peak_percent": resources.get("process_cpu_peak_percent"),
            "ram_peak_bytes": resources.get("process_rss_peak_bytes"),
            "vram_peak_bytes": resources.get("cuda_peak_allocated_bytes"),
            "storage_consumed_bytes": resources.get("storage_consumption_delta_bytes"),
        })
    return {
        "experiment_count": len(selected),
        "timeline": timeline,
        "comparison": compare_experiments(selected, model_family=model_family),
        "read_only": True,
    }
