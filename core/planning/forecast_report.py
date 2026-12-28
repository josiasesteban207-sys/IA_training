"""Chart-ready and JSON-serializable preflight forecast reports."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.planning.training_estimator import TrainingForecast


def build_forecast_report(forecast: TrainingForecast, hardware: dict[str, Any], storage: dict[str, Any] | None = None) -> dict[str, Any]:
    gpu_items = hardware.get("gpu") or []
    gpu_total = sum(int(item.get("total_bytes", 0)) for item in gpu_items)
    gpu_free = sum(int(item.get("free_bytes", 0)) for item in gpu_items)
    ram_total = int(hardware.get("ram_total_bytes") or 0)
    ram_used = int(hardware.get("ram_used_bytes") or 0)
    storage_total = int((storage or {}).get("total_bytes") or 0)
    storage_used = int((storage or {}).get("used_bytes") or 0)
    storage_free = int((storage or {}).get("free_bytes") or 0)
    resource_chart = []
    if gpu_total:
        resource_chart.append({
            "resource": "VRAM", "current_used_bytes": gpu_total-gpu_free,
            "available_now_bytes": gpu_free, "total_bytes": gpu_total,
            "predicted_peak_bytes": forecast.predicted_peak_vram_bytes,
        })
    if ram_total:
        resource_chart.append({
            "resource": "RAM", "current_used_bytes": ram_used,
            "available_now_bytes": max(0, ram_total-ram_used), "total_bytes": ram_total,
            "predicted_peak_bytes": forecast.predicted_peak_ram_bytes,
        })
    if storage_total:
        resource_chart.append({
            "resource": "HDD", "current_used_bytes": storage_used,
            "available_now_bytes": storage_free, "total_bytes": storage_total,
            "predicted_additional_bytes": forecast.estimated_storage_bytes,
        })
    duration_chart = []
    if forecast.estimated_seconds is not None:
        duration_chart = [
            {"scenario": "Optimista", "seconds": forecast.optimistic_seconds},
            {"scenario": "Esperado", "seconds": forecast.estimated_seconds},
            {"scenario": "Conservador", "seconds": forecast.conservative_seconds},
        ]
    return {
        "report_type": "training_preflight_forecast",
        "time_calibrated": forecast.time_calibrated,
        "confidence": forecast.confidence,
        "forecast": forecast.to_dict(),
        "hardware_snapshot": hardware,
        "storage_snapshot": storage,
        "charts": {"resource_usage": resource_chart, "duration_scenarios": duration_chart},
        "warnings": [
            "Los valores actuales de hardware son una captura puntual, no una garantía del consumo durante todo el trabajo.",
            "Los picos de VRAM/RAM solo se muestran si se midieron o estimaron mediante un piloto representativo.",
            "La duración es una predicción y debe recalibrarse con telemetría del entrenamiento real.",
        ],
    }


def save_forecast_report(report: dict[str, Any], destination: str | Path) -> Path:
    """Write atomically; caller must preflight available disk capacity."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)
    return target
