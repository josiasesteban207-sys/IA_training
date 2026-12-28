"""Regression, threshold and uncertainty analysis for paired LLM evaluations.

The module produces review signals only. It never promotes or deploys models.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from typing import Any, Mapping, Sequence

from core.llm.semantic_evaluation import _validate_report


def _case_set_fingerprint(case_ids: set[str]) -> str:
    payload = json.dumps(sorted(case_ids), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _finite_unit(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} debe ser numérico.")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{label} debe ser finito y estar entre 0 y 1.")
    return result


def _validated_reports(
    reports: Sequence[Mapping[str, object]], *, minimum: int
) -> tuple[str, list[dict[str, dict[str, float]]], set[str], set[str]]:
    if isinstance(reports, (str, bytes)) or not isinstance(reports, Sequence):
        raise TypeError("reports debe ser una secuencia de informes.")
    if len(reports) < minimum:
        raise ValueError(f"Se requieren al menos {minimum} informes.")
    validated = [_validate_report(report) for report in reports]
    evaluator_ids = {item[0] for item in validated}
    if len(evaluator_ids) != 1:
        raise ValueError("Todos los informes deben usar el mismo evaluator_id.")
    first = validated[0][1]
    case_ids = set(first)
    dimensions = set(next(iter(first.values())))
    for _, results in validated:
        if set(results) != case_ids:
            raise ValueError("Los informes deben cubrir exactamente los mismos casos.")
        if any(set(scores) != dimensions for scores in results.values()):
            raise ValueError("Todos los informes deben usar las mismas dimensiones.")
    return next(iter(evaluator_ids)), [item[1] for item in validated], case_ids, dimensions


def derive_evaluation_thresholds(
    historical_reports: Sequence[Mapping[str, object]],
    *,
    minimum_drop: float = 0.02,
    volatility_multiplier: float = 2.0,
) -> dict[str, Any]:
    """Derive per-dimension monitoring tolerances from historical run variability.

    Threshold = max(minimum_drop, volatility_multiplier * population_stddev
    of per-run means). This is a monitoring heuristic, not a statistical
    guarantee or a substitute for domain-specific quality requirements.
    """
    floor = _finite_unit(minimum_drop, "minimum_drop")
    if (
        isinstance(volatility_multiplier, bool)
        or not isinstance(volatility_multiplier, (int, float))
        or not math.isfinite(float(volatility_multiplier))
        or not 0.0 <= float(volatility_multiplier) <= 10.0
    ):
        raise ValueError("volatility_multiplier debe estar entre 0 y 10.")
    evaluator_id, runs, case_ids, dimensions = _validated_reports(
        historical_reports, minimum=3
    )
    thresholds: dict[str, dict[str, float]] = {}
    for dimension in sorted(dimensions):
        run_means = [
            statistics.fmean(scores[dimension] for scores in run.values())
            for run in runs
        ]
        volatility = statistics.pstdev(run_means)
        thresholds[dimension] = {
            "threshold": min(1.0, max(floor, float(volatility_multiplier) * volatility)),
            "historical_mean": statistics.fmean(run_means),
            "historical_volatility": volatility,
            "run_count": len(runs),
        }
    return {
        "schema": "llm_evaluation_thresholds_v1",
        "evaluator_id": evaluator_id,
        "case_count": len(case_ids),
        "case_set_sha256": _case_set_fingerprint(case_ids),
        "dimensions": thresholds,
        "minimum_drop": floor,
        "volatility_multiplier": float(volatility_multiplier),
        "method": "max_floor_or_scaled_population_stddev_of_run_means",
        "human_review_required": True,
        "automated_decision": False,
    }


def _percentile(values: list[float], probability: float) -> float:
    position = (len(values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1.0 - fraction) + values[upper] * fraction


def _paired_interval(
    deltas: list[float], *, samples: int, confidence_level: float, seed: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    count = len(deltas)
    means = [
        statistics.fmean(rng.choice(deltas) for _ in range(count))
        for _ in range(samples)
    ]
    means.sort()
    alpha = (1.0 - confidence_level) / 2.0
    return _percentile(means, alpha), _percentile(means, 1.0 - alpha)


def analyze_evaluation_regressions(
    baseline: Mapping[str, object],
    candidate: Mapping[str, object],
    *,
    thresholds: float | Mapping[str, float] = 0.02,
    bootstrap_samples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
    minimum_cases: int = 10,
) -> dict[str, Any]:
    """Estimate paired candidate-minus-baseline deltas and flag material drops."""
    evaluator_id, runs, case_ids, dimensions = _validated_reports(
        [baseline, candidate], minimum=2
    )
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or not 100 <= bootstrap_samples <= 50000:
        raise ValueError("bootstrap_samples debe estar entre 100 y 50000.")
    if bootstrap_samples * len(case_ids) * len(dimensions) > 10_000_000:
        raise ValueError("El presupuesto bootstrap supera 10000000 operaciones de puntuación.")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not math.isfinite(float(confidence_level))
        or not 0.0 < float(confidence_level) < 1.0
    ):
        raise ValueError("confidence_level debe estar entre 0 y 1.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed debe ser entero.")
    if isinstance(minimum_cases, bool) or not isinstance(minimum_cases, int) or minimum_cases < 2:
        raise ValueError("minimum_cases debe ser entero >= 2.")

    if isinstance(thresholds, Mapping) and thresholds.get("schema") == "llm_evaluation_thresholds_v1":
        if thresholds.get("evaluator_id") != evaluator_id:
            raise ValueError("Los umbrales históricos deben usar el mismo evaluator_id.")
        if thresholds.get("case_count") != len(case_ids) or thresholds.get("case_set_sha256") != _case_set_fingerprint(case_ids):
            raise ValueError("Los umbrales históricos deben proceder del mismo conjunto de casos.")
        threshold_dimensions = thresholds.get("dimensions")
        if not isinstance(threshold_dimensions, Mapping) or set(threshold_dimensions) != dimensions:
            raise ValueError("Los umbrales históricos deben incluir exactamente todas las dimensiones.")
        limits = {}
        for name in dimensions:
            dimension_config = threshold_dimensions[name]
            if not isinstance(dimension_config, Mapping):
                raise ValueError(f"thresholds.{name} debe ser un mapping.")
            limits[name] = _finite_unit(
                dimension_config.get("threshold"), f"thresholds.{name}.threshold"
            )
    elif isinstance(thresholds, Mapping):
        if set(thresholds) != dimensions:
            raise ValueError("thresholds debe incluir exactamente todas las dimensiones.")
        limits = {name: _finite_unit(value, f"thresholds.{name}") for name, value in thresholds.items()}
    else:
        common = _finite_unit(thresholds, "thresholds")
        limits = {name: common for name in dimensions}

    baseline_scores, candidate_scores = runs
    dimension_results: dict[str, dict[str, Any]] = {}
    alerts: list[dict[str, str]] = []
    for index, dimension in enumerate(sorted(dimensions)):
        deltas = [
            candidate_scores[case_id][dimension] - baseline_scores[case_id][dimension]
            for case_id in sorted(case_ids)
        ]
        mean_delta = statistics.fmean(deltas)
        lower, upper = _paired_interval(
            deltas,
            samples=bootstrap_samples,
            confidence_level=float(confidence_level),
            seed=seed + index,
        )
        limit = limits[dimension]
        if len(case_ids) < minimum_cases:
            status = "insufficient_evidence"
        elif upper < -limit:
            status = "regression"
            alerts.append({
                "dimension": dimension,
                "severity": "high",
                "code": "confidence_interval_below_tolerance",
            })
        elif mean_delta < -limit:
            status = "watch"
            alerts.append({
                "dimension": dimension,
                "severity": "medium",
                "code": "mean_drop_exceeds_tolerance_interval_overlaps",
            })
        else:
            status = "no_material_regression_detected"
        dimension_results[dimension] = {
            "baseline_mean": statistics.fmean(
                baseline_scores[case_id][dimension] for case_id in case_ids
            ),
            "candidate_mean": statistics.fmean(
                candidate_scores[case_id][dimension] for case_id in case_ids
            ),
            "mean_delta": mean_delta,
            "confidence_interval": {
                "level": float(confidence_level),
                "method": "paired_percentile_bootstrap",
                "lower": lower,
                "upper": upper,
                "samples": bootstrap_samples,
                "seed": seed + index,
            },
            "maximum_allowed_drop": limit,
            "sample_count": len(case_ids),
            "status": status,
        }

    statuses = [item["status"] for item in dimension_results.values()]
    overall = (
        "insufficient_evidence"
        if all(status == "insufficient_evidence" for status in statuses)
        else "regression_detected"
        if any(status == "regression" for status in statuses)
        else "watch"
        if any(status == "watch" for status in statuses)
        else "no_material_regression_detected"
    )
    return {
        "schema": "llm_evaluation_regression_analysis_v1",
        "evaluator_id": evaluator_id,
        "case_count": len(case_ids),
        "overall_status": overall,
        "dimensions": dimension_results,
        "alerts": alerts,
        "alert_count": len(alerts),
        "human_review_required": True,
        "automated_decision": False,
        "promotion_performed": False,
        "deployment_performed": False,
    }
