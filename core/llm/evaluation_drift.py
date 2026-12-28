"""Distribution drift monitoring for sanitized LLM evaluation scores.

The module compares numeric score distributions only. It does not retain case
content, infer causes, or authorize model changes.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

_NAME = re.compile(r"^[a-zA-Z][a-zA-Z0-9_.:-]{0,63}$")
_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")
_MAX_RECORDS = 100_000


def _unit(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} debe ser numérico.")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{label} debe ser finito y estar entre 0 y 1.")
    return result


def _positive(value: object, label: str, *, maximum: float = 10.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} debe ser numérico.")
    result = float(value)
    if not math.isfinite(result) or not 0.0 < result <= maximum:
        raise ValueError(f"{label} debe ser mayor que 0 y <= {maximum}.")
    return result


def _minimum(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError(f"{label} debe ser un entero >= 2.")
    return value


def _normalize_records(
    records: Sequence[Mapping[str, object]], label: str
) -> tuple[list[dict[str, float]], set[str]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence) or not records:
        raise ValueError(f"{label} debe ser una secuencia no vacía.")
    if len(records) > _MAX_RECORDS:
        raise ValueError(f"{label} supera el límite de {_MAX_RECORDS} registros.")
    normalized: list[dict[str, float]] = []
    identifiers: set[str] = set()
    expected_dimensions: set[str] | None = None
    for row in records:
        if not isinstance(row, Mapping):
            raise TypeError(f"Cada elemento de {label} debe ser un mapping.")
        case_id = row.get("case_id")
        if not isinstance(case_id, str) or not _ID.fullmatch(case_id):
            raise ValueError("case_id debe ser un identificador válido.")
        if case_id in identifiers:
            raise ValueError("Los case_id deben ser únicos.")
        identifiers.add(case_id)
        scores = row.get("scores")
        if not isinstance(scores, Mapping) or not scores:
            raise ValueError("scores debe ser un mapping no vacío.")
        dimensions = set(scores)
        if any(not isinstance(name, str) or not _NAME.fullmatch(name) for name in dimensions):
            raise ValueError("Cada dimensión debe tener un nombre controlado.")
        if expected_dimensions is None:
            expected_dimensions = dimensions
        elif dimensions != expected_dimensions:
            raise ValueError("Todas las filas deben incluir las mismas dimensiones.")
        normalized.append({
            name: _unit(value, f"scores.{name}") for name, value in scores.items()
        })
    assert expected_dimensions is not None
    return normalized, expected_dimensions


def _histogram(
    rows: list[dict[str, float]], dimensions: set[str], bin_count: int, smoothing: float
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for dimension in sorted(dimensions):
        counts = [0] * bin_count
        values = [row[dimension] for row in rows]
        for value in values:
            counts[min(int(value * bin_count), bin_count - 1)] += 1
        denominator = len(values) + smoothing * bin_count
        probabilities = [(count + smoothing) / denominator for count in counts]
        output[dimension] = {
            "sample_count": len(values),
            "bin_counts": counts,
            "bin_probabilities": probabilities,
            "mean_score": math.fsum(values) / len(values),
            "minimum_score": min(values),
            "maximum_score": max(values),
        }
    return output


def build_score_distribution_profile(
    records: Sequence[Mapping[str, object]],
    *,
    bin_count: int = 10,
    smoothing: float = 1e-6,
) -> dict[str, Any]:
    """Build per-dimension normalized histograms from bounded scores in [0, 1]."""
    rows, dimensions = _normalize_records(records, "records")
    if isinstance(bin_count, bool) or not isinstance(bin_count, int) or not 2 <= bin_count <= 20:
        raise ValueError("bin_count debe ser un entero entre 2 y 20.")
    smoothing_value = _positive(smoothing, "smoothing", maximum=0.1)
    histograms = _histogram(rows, dimensions, bin_count, smoothing_value)
    return {
        "schema": "llm_score_distribution_profile_v1",
        "sample_count": len(rows),
        "dimension_count": len(dimensions),
        "bin_count": bin_count,
        "dimensions": histograms,
        "smoothing": smoothing_value,
        "case_ids_retained": False,
        "raw_content_retained": False,
        "automated_decision": False,
    }


def _psi(reference: list[float], current: list[float]) -> float:
    return math.fsum(
        (new - old) * math.log(new / old)
        for old, new in zip(reference, current)
    )


def _js_divergence(reference: list[float], current: list[float]) -> float:
    middle = [(old + new) / 2.0 for old, new in zip(reference, current)]
    left = math.fsum(
        old * math.log2(old / mid)
        for old, mid in zip(reference, middle) if old > 0.0
    )
    right = math.fsum(
        new * math.log2(new / mid)
        for new, mid in zip(current, middle) if new > 0.0
    )
    return max(0.0, 0.5 * (left + right))


def compare_score_distributions(
    reference_records: Sequence[Mapping[str, object]],
    current_records: Sequence[Mapping[str, object]],
    *,
    bin_count: int = 10,
    minimum_cases: int = 30,
    psi_threshold: float = 0.20,
    js_threshold: float = 0.10,
    smoothing: float = 1e-6,
) -> dict[str, Any]:
    """Compare score histograms with PSI and base-2 Jensen-Shannon divergence.

    Thresholds are configurable monitoring heuristics, not universal standards.
    """
    reference, reference_dimensions = _normalize_records(reference_records, "reference_records")
    current, current_dimensions = _normalize_records(current_records, "current_records")
    if reference_dimensions != current_dimensions:
        raise ValueError("Los conjuntos deben incluir exactamente las mismas dimensiones.")
    if isinstance(bin_count, bool) or not isinstance(bin_count, int) or not 2 <= bin_count <= 20:
        raise ValueError("bin_count debe ser un entero entre 2 y 20.")
    minimum = _minimum(minimum_cases, "minimum_cases")
    psi_limit = _positive(psi_threshold, "psi_threshold", maximum=10.0)
    js_limit = _positive(js_threshold, "js_threshold", maximum=1.0)
    smoothing_value = _positive(smoothing, "smoothing", maximum=0.1)

    reference_hist = _histogram(reference, reference_dimensions, bin_count, smoothing_value)
    current_hist = _histogram(current, current_dimensions, bin_count, smoothing_value)
    dimensions: dict[str, dict[str, Any]] = {}
    shifted: list[str] = []
    for name in sorted(reference_dimensions):
        old = reference_hist[name]["bin_probabilities"]
        new = current_hist[name]["bin_probabilities"]
        psi = _psi(old, new)
        js = _js_divergence(old, new)
        is_shifted = psi > psi_limit or js > js_limit
        if is_shifted:
            shifted.append(name)
        dimensions[name] = {
            "psi": psi,
            "jensen_shannon_divergence": js,
            "reference_mean": reference_hist[name]["mean_score"],
            "current_mean": current_hist[name]["mean_score"],
            "mean_delta": current_hist[name]["mean_score"] - reference_hist[name]["mean_score"],
            "reference_bin_counts": reference_hist[name]["bin_counts"],
            "current_bin_counts": current_hist[name]["bin_counts"],
            "status": "distribution_shift" if is_shifted else "within_thresholds",
        }

    adequate = len(reference) >= minimum and len(current) >= minimum
    # Keep evidence sufficiency separate from the observed monitoring signal.
    # A small sample can trigger review, but cannot upgrade evidence quality.
    status = (
        "insufficient_evidence" if not adequate
        else "distribution_shift" if shifted
        else "within_thresholds"
    )
    return {
        "schema": "llm_score_distribution_comparison_v1",
        "reference_sample_count": len(reference),
        "current_sample_count": len(current),
        "minimum_cases": minimum,
        "bin_count": bin_count,
        "psi_threshold": psi_limit,
        "js_threshold": js_limit,
        "dimensions": dimensions,
        "shifted_dimensions": shifted,
        "shift_detected": bool(shifted),
        "signal_status": "distribution_shift" if shifted else "within_thresholds",
        "sample_adequate": adequate,
        "status": status,
        "method": "equal_width_histograms_psi_and_base2_jensen_shannon",
        "case_ids_retained": False,
        "raw_content_retained": False,
        "human_review_required": True,
        "automated_decision": False,
    }


def analyze_temporal_score_drift(
    windows: Sequence[Mapping[str, object]],
    *,
    bin_count: int = 10,
    minimum_cases: int = 30,
    psi_threshold: float = 0.20,
    js_threshold: float = 0.10,
    smoothing: float = 1e-6,
    persistence_windows: int = 2,
) -> dict[str, Any]:
    """Compare each ordered window to the first window and detect persistent shifts."""
    if isinstance(windows, (str, bytes)) or not isinstance(windows, Sequence) or len(windows) < 2:
        raise ValueError("Se requieren al menos dos ventanas temporales.")
    if isinstance(persistence_windows, bool) or not isinstance(persistence_windows, int) or persistence_windows < 1:
        raise ValueError("persistence_windows debe ser un entero >= 1.")
    window_ids: set[str] = set()
    normalized_windows: list[tuple[str, Sequence[Mapping[str, object]]]] = []
    for window in windows:
        if not isinstance(window, Mapping):
            raise TypeError("Cada ventana debe ser un mapping.")
        window_id = window.get("window_id")
        if not isinstance(window_id, str) or not _ID.fullmatch(window_id):
            raise ValueError("window_id debe ser un identificador válido.")
        if window_id in window_ids:
            raise ValueError("Los window_id deben ser únicos.")
        window_ids.add(window_id)
        records = window.get("records")
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise ValueError("records de cada ventana debe ser una secuencia.")
        normalized_windows.append((window_id, records))

    baseline_id, baseline_records = normalized_windows[0]
    comparisons = []
    for window_id, records in normalized_windows[1:]:
        comparison = compare_score_distributions(
            baseline_records, records, bin_count=bin_count,
            minimum_cases=minimum_cases, psi_threshold=psi_threshold,
            js_threshold=js_threshold, smoothing=smoothing,
        )
        comparisons.append({
            "window_id": window_id,
            "reference_window_id": baseline_id,
            "status": comparison["status"],
            "shift_detected": comparison["shift_detected"],
            "sample_adequate": comparison["sample_adequate"],
            "shifted_dimensions": comparison["shifted_dimensions"],
            "dimensions": comparison["dimensions"],
            "reference_sample_count": comparison["reference_sample_count"],
            "current_sample_count": comparison["current_sample_count"],
        })

    streak = 0
    for item in reversed(comparisons):
        if item["shift_detected"]:
            streak += 1
        else:
            break
    persistent = streak >= persistence_windows
    any_shift = any(item["shift_detected"] for item in comparisons)
    insufficient = any(not item["sample_adequate"] for item in comparisons)
    status = (
        "insufficient_evidence" if insufficient
        else "persistent_distribution_shift" if persistent
        else "distribution_shift_detected" if any_shift
        else "within_thresholds"
    )
    return {
        "schema": "llm_temporal_score_drift_v1",
        "baseline_window_id": baseline_id,
        "window_count": len(normalized_windows),
        "comparison_count": len(comparisons),
        "comparisons": comparisons,
        "latest_shift_streak": streak,
        "persistence_windows": persistence_windows,
        "persistent_shift": persistent,
        "shift_detected": any_shift,
        "status": status,
        "window_order_source": "caller_supplied_sequence",
        "raw_content_retained": False,
        "automated_decision": False,
        "human_review_required": True,
    }


def build_evaluation_drift_report(
    reference_records: Sequence[Mapping[str, object]],
    current_records: Sequence[Mapping[str, object]],
    *,
    temporal_windows: Sequence[Mapping[str, object]] | None = None,
    bin_count: int = 10,
    minimum_cases: int = 30,
    psi_threshold: float = 0.20,
    js_threshold: float = 0.10,
    smoothing: float = 1e-6,
    persistence_windows: int = 2,
) -> dict[str, Any]:
    """Create a human-review report for current and optional temporal drift."""
    comparison = compare_score_distributions(
        reference_records, current_records, bin_count=bin_count,
        minimum_cases=minimum_cases, psi_threshold=psi_threshold,
        js_threshold=js_threshold, smoothing=smoothing,
    )
    temporal = None
    if temporal_windows is not None:
        temporal = analyze_temporal_score_drift(
            temporal_windows, bin_count=bin_count, minimum_cases=minimum_cases,
            psi_threshold=psi_threshold, js_threshold=js_threshold,
            smoothing=smoothing, persistence_windows=persistence_windows,
        )
    signals = comparison["shift_detected"]
    if temporal is not None:
        signals = signals or temporal["shift_detected"]
    insufficient = not comparison["sample_adequate"] or (
        temporal is not None and temporal["status"] == "insufficient_evidence"
    )
    overall = (
        "review_required" if signals
        else "insufficient_evidence" if insufficient
        else "within_configured_thresholds"
    )
    return {
        "schema": "llm_evaluation_drift_report_v1",
        "distribution_comparison": comparison,
        "temporal_analysis": temporal,
        "overall_status": overall,
        "human_review_required": True,
        "cause_established": False,
        "automated_decision": False,
        "model_modified": False,
        "promotion_performed": False,
        "deployment_performed": False,
    }
