"""Compare observed experiment resources with preflight estimates."""
from __future__ import annotations

from typing import Any


def analyze_resource_usage(preflight: dict[str, Any], observed: dict[str, Any]) -> dict[str, Any]:
    """Return transparent comparisons and conservative, non-actioning advice."""
    comparisons: dict[str, Any] = {}
    pairs = (
        ("predicted_peak_ram_bytes", "process_rss_peak_bytes", "RAM"),
        ("predicted_peak_vram_bytes", "cuda_peak_allocated_bytes", "VRAM"),
    )
    recommendations: list[str] = []
    anomalies: list[str] = []
    for estimate_key, actual_key, label in pairs:
        estimate, actual = preflight.get(estimate_key), observed.get(actual_key)
        if estimate is None or actual is None:
            comparisons[label.lower()] = {"status": "unknown", "estimated_bytes": estimate, "observed_bytes": actual}
            continue
        ratio = actual / estimate if estimate else None
        comparisons[label.lower()] = {
            "status": "within_estimate" if actual <= estimate else "exceeded_estimate",
            "estimated_bytes": estimate,
            "observed_bytes": actual,
            "observed_to_estimated_ratio": ratio,
        }
        if actual > estimate:
            anomalies.append(f"{label} observado superó la estimación previa.")
            recommendations.append(f"Recalibrar el presupuesto de {label} con ejecuciones comparables.")
    free_start, free_end = observed.get("storage_free_start_bytes"), observed.get("storage_free_end_bytes")
    storage_delta = None
    if free_start is not None and free_end is not None:
        storage_delta = free_start - free_end
        if storage_delta < 0:
            recommendations.append("El espacio libre aumentó durante la ejecución; otros procesos pudieron modificar el volumen.")
    if observed.get("sample_count", 0) < 2:
        recommendations.append("Aumentar la duración de la medición o reducir el intervalo para obtener más muestras.")
    if observed.get("cuda_peak_allocated_bytes") is None:
        recommendations.append("VRAM no disponible: el experimento pudo ejecutarse en CPU o el sensor CUDA no respondió.")
    if not recommendations:
        recommendations.append("No se detectaron desviaciones en las métricas disponibles; conservar esta medición como referencia.")
    return {
        "comparisons": comparisons,
        "storage_consumption_delta_bytes": storage_delta,
        "anomalies": anomalies,
        "recommendations": recommendations,
        "automated_changes": False,
    }
