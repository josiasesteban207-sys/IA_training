"""Score calibration and confidence reliability analysis for LLM evaluations.

The module consumes caller-provided numeric labels only. It never retains
prompts, completions, personal attributes, or free-form reviewer notes.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence


_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")
_MAX_RECORDS = 100_000


def _identifier(value: object, label: str = "case_id") -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{label} debe ser un identificador válido.")
    return value


def _unit_value(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} debe ser numérico.")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{label} debe ser finito y estar entre 0 y 1.")
    return result


def _records(value: object, label: str) -> Sequence[Mapping[str, object]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"{label} debe ser una secuencia no vacía.")
    if len(value) > _MAX_RECORDS:
        raise ValueError(f"{label} supera el límite de {_MAX_RECORDS} registros.")
    if any(not isinstance(row, Mapping) for row in value):
        raise TypeError(f"Cada elemento de {label} debe ser un mapping.")
    return value


def _case_ids(rows: Sequence[Mapping[str, object]]) -> list[str]:
    ids = [_identifier(row.get("case_id")) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Los case_id deben ser únicos.")
    return ids


def analyze_score_calibration(
    records: Sequence[Mapping[str, object]],
    *,
    minimum_cases: int = 10,
    maximum_mean_absolute_error: float = 0.10,
) -> dict[str, Any]:
    """Compare continuous evaluator scores with matched human reference scores.

    Each row contains case_id, predicted_score, and reference_score in [0, 1].
    The threshold is a caller-selected review tolerance, not a universal
    quality standard.
    """
    rows = _records(records, "records")
    _case_ids(rows)
    if isinstance(minimum_cases, bool) or not isinstance(minimum_cases, int) or minimum_cases < 2:
        raise ValueError("minimum_cases debe ser un entero >= 2.")
    threshold = _unit_value(maximum_mean_absolute_error, "maximum_mean_absolute_error")

    absolute_errors: list[float] = []
    signed_errors: list[float] = []
    squared_errors: list[float] = []
    for row in rows:
        predicted = _unit_value(row.get("predicted_score"), "predicted_score")
        reference = _unit_value(row.get("reference_score"), "reference_score")
        signed = predicted - reference
        absolute_errors.append(abs(signed))
        signed_errors.append(signed)
        squared_errors.append(signed * signed)

    count = len(rows)
    mae = math.fsum(absolute_errors) / count
    sufficient = count >= minimum_cases
    status = (
        "insufficient_evidence" if not sufficient
        else "score_error_signal" if mae > threshold and not math.isclose(mae, threshold, rel_tol=1e-12, abs_tol=1e-12)
        else "within_error_tolerance"
    )
    return {
        "schema": "llm_score_calibration_v1",
        "sample_count": count,
        "minimum_cases": minimum_cases,
        "mean_absolute_error": mae,
        "root_mean_squared_error": math.sqrt(math.fsum(squared_errors) / count),
        "mean_signed_error": math.fsum(signed_errors) / count,
        "maximum_mean_absolute_error": threshold,
        "sample_adequate": sufficient,
        "status": status,
        "human_reference_used": True,
        "case_content_retained": False,
        "automated_approval": False,
    }


def build_reliability_curve(
    records: Sequence[Mapping[str, object]],
    *,
    bin_count: int = 10,
    minimum_samples: int = 20,
) -> dict[str, Any]:
    """Group confidence estimates into equal-width bins and compare them to outcomes.

    Each row contains a unique case_id, confidence in [0, 1], and a binary
    outcome (bool or integer 0/1). Confidence 1.0 is included in the final bin.
    """
    rows = _records(records, "records")
    _case_ids(rows)
    if isinstance(bin_count, bool) or not isinstance(bin_count, int) or not 2 <= bin_count <= 20:
        raise ValueError("bin_count debe ser un entero entre 2 y 20.")
    if isinstance(minimum_samples, bool) or not isinstance(minimum_samples, int) or minimum_samples < 2:
        raise ValueError("minimum_samples debe ser un entero >= 2.")

    buckets: list[list[tuple[float, float]]] = [[] for _ in range(bin_count)]
    for row in rows:
        confidence = _unit_value(row.get("confidence"), "confidence")
        outcome = row.get("outcome")
        if isinstance(outcome, bool):
            observed = float(outcome)
        elif isinstance(outcome, int) and outcome in (0, 1):
            observed = float(outcome)
        else:
            raise ValueError("outcome debe ser bool o entero 0/1.")
        index = min(int(confidence * bin_count), bin_count - 1)
        buckets[index].append((confidence, observed))

    bins: list[dict[str, object]] = []
    weighted_error = 0.0
    maximum_error = 0.0
    sparse_count = 0
    for index, bucket in enumerate(buckets):
        lower = index / bin_count
        upper = (index + 1) / bin_count
        if not bucket:
            bins.append({
                "index": index, "lower_bound": lower, "upper_bound": upper,
                "sample_count": 0, "mean_confidence": None,
                "observed_accuracy": None, "calibration_gap": None,
            })
            continue
        mean_confidence = math.fsum(item[0] for item in bucket) / len(bucket)
        accuracy = math.fsum(item[1] for item in bucket) / len(bucket)
        gap = mean_confidence - accuracy
        weighted_error += len(bucket) * abs(gap)
        maximum_error = max(maximum_error, abs(gap))
        bins.append({
            "index": index, "lower_bound": lower, "upper_bound": upper,
            "sample_count": len(bucket), "mean_confidence": mean_confidence,
            "observed_accuracy": accuracy, "calibration_gap": gap,
        })

    count = len(rows)
    sufficient = count >= minimum_samples
    sparse_count = sum(
        0 < int(item["sample_count"]) < max(2, minimum_samples // bin_count)
        for item in bins
    )
    return {
        "schema": "llm_confidence_reliability_v1",
        "sample_count": count,
        "minimum_samples": minimum_samples,
        "bin_count": bin_count,
        "bins": bins,
        "expected_calibration_error": weighted_error / count,
        "maximum_calibration_error": maximum_error,
        "sparse_bin_count": sparse_count,
        "sample_adequate": sufficient,
        "status": "measured" if sufficient else "insufficient_evidence",
        "method": "equal_width_bins",
        "outcome_source": "caller_supplied_binary_labels",
        "raw_content_retained": False,
        "automated_approval": False,
    }


def detect_confidence_miscalibration(
    records: Sequence[Mapping[str, object]],
    *,
    overconfidence_tolerance: float = 0.10,
    bin_count: int = 10,
    minimum_samples: int = 20,
    minimum_bin_samples: int = 5,
) -> dict[str, Any]:
    """Flag bins where confidence materially differs from observed accuracy."""
    tolerance = _unit_value(overconfidence_tolerance, "overconfidence_tolerance")
    if isinstance(minimum_bin_samples, bool) or not isinstance(minimum_bin_samples, int) or minimum_bin_samples < 2:
        raise ValueError("minimum_bin_samples debe ser un entero >= 2.")
    reliability = build_reliability_curve(
        records, bin_count=bin_count, minimum_samples=minimum_samples
    )
    eligible = [
        item for item in reliability["bins"]
        if int(item["sample_count"]) >= minimum_bin_samples
    ]
    overconfident = [
        int(item["index"]) for item in eligible
        if float(item["calibration_gap"]) > tolerance and not math.isclose(float(item["calibration_gap"]), tolerance, rel_tol=1e-12, abs_tol=1e-12)
    ]
    underconfident = [
        int(item["index"]) for item in eligible
        if float(item["calibration_gap"]) < -tolerance and not math.isclose(float(item["calibration_gap"]), -tolerance, rel_tol=1e-12, abs_tol=1e-12)
    ]
    if not reliability["sample_adequate"] or not eligible:
        status = "insufficient_evidence"
    elif overconfident:
        status = "overconfidence_signal"
    elif underconfident:
        status = "underconfidence_signal"
    else:
        status = "within_tolerance"

    return {
        "schema": "llm_confidence_miscalibration_v1",
        "sample_count": reliability["sample_count"],
        "eligible_bin_count": len(eligible),
        "minimum_bin_samples": minimum_bin_samples,
        "overconfidence_tolerance": tolerance,
        "overconfident_bin_indices": overconfident,
        "underconfident_bin_indices": underconfident,
        "status": status,
        "reliability": reliability,
        "human_review_required": True,
        "causation_established": False,
        "automated_decision": False,
    }


def build_calibration_report(
    score_records: Sequence[Mapping[str, object]],
    confidence_records: Sequence[Mapping[str, object]],
    *,
    minimum_score_cases: int = 10,
    maximum_mean_absolute_error: float = 0.10,
    bin_count: int = 10,
    minimum_confidence_samples: int = 20,
    minimum_bin_samples: int = 5,
    overconfidence_tolerance: float = 0.10,
) -> dict[str, Any]:
    """Build a consolidated, human-review calibration report."""
    score_report = analyze_score_calibration(
        score_records,
        minimum_cases=minimum_score_cases,
        maximum_mean_absolute_error=maximum_mean_absolute_error,
    )
    confidence_report = detect_confidence_miscalibration(
        confidence_records,
        overconfidence_tolerance=overconfidence_tolerance,
        bin_count=bin_count,
        minimum_samples=minimum_confidence_samples,
        minimum_bin_samples=minimum_bin_samples,
    )
    statuses = {score_report["status"], confidence_report["status"]}
    if "insufficient_evidence" in statuses:
        overall = "insufficient_evidence"
    elif "score_error_signal" in statuses or "overconfidence_signal" in statuses:
        overall = "review_required"
    elif "underconfidence_signal" in statuses:
        overall = "review_required"
    else:
        overall = "within_configured_tolerances"
    return {
        "schema": "llm_calibration_report_v1",
        "score_calibration": score_report,
        "confidence_calibration": confidence_report,
        "overall_status": overall,
        "human_review_required": True,
        "raw_content_retained": False,
        "automated_decision": False,
        "promotion_performed": False,
        "deployment_performed": False,
    }
