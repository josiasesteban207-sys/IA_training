"""Explainable metric gates; evaluation does not promote or deploy models."""
from __future__ import annotations

import math
from typing import Any


def evaluate_candidate(
    metrics: dict[str, float],
    policy: dict[str, dict[str, Any]],
    *,
    baseline_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate thresholds and optional minimum improvements for each metric.

    Policy example: {"accuracy": {"direction": "max", "threshold": 0.9,
    "min_improvement": 0.01}}. Missing or non-finite values fail closed.
    """
    if not policy:
        raise ValueError("La política debe definir al menos una métrica.")
    checks = {}
    for name, rule in policy.items():
        if not isinstance(rule, dict) or rule.get("direction") not in {"min", "max"}:
            raise ValueError(f"Regla inválida para la métrica {name!r}.")
        threshold = rule.get("threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
            raise ValueError(f"Umbral no válido para {name!r}.")
        candidate = metrics.get(name)
        valid_candidate = isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and math.isfinite(float(candidate))
        passed_threshold = valid_candidate and (candidate >= threshold if rule["direction"] == "max" else candidate <= threshold)
        baseline = (baseline_metrics or {}).get(name)
        min_improvement = rule.get("min_improvement")
        improvement = None
        passed_improvement = True
        if min_improvement is not None:
            if isinstance(min_improvement, bool) or not isinstance(min_improvement, (int, float)) or min_improvement < 0:
                raise ValueError(f"min_improvement no válido para {name!r}.")
            valid_baseline = isinstance(baseline, (int, float)) and not isinstance(baseline, bool) and math.isfinite(float(baseline))
            if not valid_candidate or not valid_baseline:
                passed_improvement = False
            else:
                improvement = float(candidate - baseline) if rule["direction"] == "max" else float(baseline - candidate)
                passed_improvement = improvement >= float(min_improvement)
        checks[name] = {
            "candidate_value": float(candidate) if valid_candidate else None,
            "threshold": float(threshold),
            "passed_threshold": bool(passed_threshold),
            "baseline_value": float(baseline) if isinstance(baseline, (int, float)) and not isinstance(baseline, bool) and math.isfinite(float(baseline)) else None,
            "improvement": improvement,
            "min_improvement": min_improvement,
            "passed_improvement": bool(passed_improvement),
            "passed": bool(passed_threshold and passed_improvement),
        }
    passed = all(item["passed"] for item in checks.values())
    return {
        "passed": passed,
        "status": "eligible_for_human_review" if passed else "rejected_by_policy",
        "checks": checks,
        "promotion_performed": False,
        "deployment_performed": False,
        "requires_human_approval": True,
    }
