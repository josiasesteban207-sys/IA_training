"""Case-level stability and robustness analysis across repeated LLM evaluations.

The module consumes normalized score reports only. It does not retain prompts,
answers, infer causes, or make model promotion/deployment decisions.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Sequence

from core.llm.semantic_evaluation import _validate_report


def _unit_value(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} debe ser numérico.")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{label} debe ser finito y estar entre 0 y 1.")
    return result


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def analyze_evaluation_robustness(
    reports: Sequence[Mapping[str, object]],
    *,
    stability_tolerance: float | Mapping[str, float] = 0.10,
    minimum_runs: int = 3,
) -> dict[str, Any]:
    """Measure per-case score dispersion across repeated, comparable reports.

    A case is marked unstable for a dimension when its population standard
    deviation across runs exceeds that dimension's configured tolerance.
    Results are descriptive review signals, not statistical guarantees.
    """
    if isinstance(reports, (str, bytes)) or not isinstance(reports, Sequence):
        raise TypeError("reports debe ser una secuencia de informes.")
    if not 2 <= len(reports) <= 100:
        raise ValueError("Se requieren entre 2 y 100 informes.")
    if isinstance(minimum_runs, bool) or not isinstance(minimum_runs, int) or minimum_runs < 2:
        raise ValueError("minimum_runs debe ser un entero >= 2.")
    if minimum_runs > 100:
        raise ValueError("minimum_runs no puede superar 100.")

    validated = [_validate_report(report) for report in reports]
    evaluator_ids = {item[0] for item in validated}
    if len(evaluator_ids) != 1:
        raise ValueError("Todos los informes deben usar el mismo evaluator_id.")

    reference = validated[0][1]
    case_ids = set(reference)
    dimensions = set(next(iter(reference.values())))
    if len(case_ids) > 10_000:
        raise ValueError("El conjunto supera el límite de 10000 casos.")
    for _, results in validated[1:]:
        if set(results) != case_ids:
            raise ValueError("Los informes deben cubrir exactamente los mismos casos.")
        if any(set(scores) != dimensions for scores in results.values()):
            raise ValueError("Todos los informes deben usar las mismas dimensiones.")

    if isinstance(stability_tolerance, Mapping):
        if set(stability_tolerance) != dimensions:
            raise ValueError("stability_tolerance debe incluir exactamente todas las dimensiones.")
        tolerances = {
            name: _unit_value(value, f"stability_tolerance.{name}")
            for name, value in stability_tolerance.items()
        }
    else:
        common = _unit_value(stability_tolerance, "stability_tolerance")
        tolerances = {name: common for name in dimensions}

    run_count = len(validated)
    sufficient_runs = run_count >= minimum_runs
    dimension_reports: dict[str, dict[str, Any]] = {}
    for dimension in sorted(dimensions):
        case_metrics: dict[str, dict[str, float]] = {}
        dispersions: list[float] = []
        unstable_ids: list[str] = []
        for case_id in sorted(case_ids):
            values = [results[case_id][dimension] for _, results in validated]
            spread = max(values) - min(values)
            deviation = statistics.pstdev(values)
            dispersions.append(deviation)
            if deviation > tolerances[dimension]:
                unstable_ids.append(case_id)
            case_metrics[case_id] = {
                "mean": statistics.fmean(values),
                "minimum": min(values),
                "maximum": max(values),
                "range": spread,
                "standard_deviation": deviation,
            }

        status = (
            "insufficient_evidence" if not sufficient_runs
            else "instability_signal" if unstable_ids
            else "stable"
        )
        dimension_reports[dimension] = {
            "stability_tolerance": tolerances[dimension],
            "mean_case_standard_deviation": statistics.fmean(dispersions),
            "p95_case_standard_deviation": _percentile(dispersions, 0.95),
            "maximum_case_standard_deviation": max(dispersions),
            "unstable_case_count": len(unstable_ids),
            "unstable_case_ids": unstable_ids,
            "case_stability": case_metrics,
            "status": status,
        }

    statuses = [item["status"] for item in dimension_reports.values()]
    overall_status = (
        "insufficient_evidence" if not sufficient_runs
        else "instability_signal" if "instability_signal" in statuses
        else "stable"
    )
    return {
        "schema": "llm_evaluation_robustness_v1",
        "evaluator_id": next(iter(evaluator_ids)),
        "run_count": run_count,
        "case_count": len(case_ids),
        "dimensions": dimension_reports,
        "minimum_runs": minimum_runs,
        "sufficient_runs": sufficient_runs,
        "overall_status": overall_status,
        "method": "per_case_population_standard_deviation_across_runs",
        "raw_content_retained": False,
        "causation_established": False,
        "automated_decision": False,
        "human_review_required": True,
    }
