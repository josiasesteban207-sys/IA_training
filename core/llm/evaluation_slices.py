"""Stratified score analysis with uncertainty-aware disparity review signals.

The module consumes caller-provided aggregate metadata only. It does not infer
protected attributes, establish causation, or make fairness/promotion decisions.
"""
from __future__ import annotations

from itertools import combinations
import math
import random
import re
import statistics
from typing import Any, Mapping, Sequence

_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")
_GROUP = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_. -]{0,63}$")
_DIMENSION = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")


def _score(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} debe ser numérico.")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{label} debe ser finito y estar entre 0 y 1.")
    return result


def _validated_slices(
    records: Sequence[Mapping[str, object]],
) -> tuple[dict[str, dict[str, list[float]]], set[str]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence) or not records:
        raise ValueError("records debe ser una secuencia no vacía.")
    grouped: dict[str, dict[str, list[float]]] = {}
    seen: set[str] = set()
    expected_dimensions: set[str] | None = None
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("Cada registro debe ser un mapping.")
        case_id = record.get("case_id")
        if not isinstance(case_id, str) or not _ID.fullmatch(case_id):
            raise ValueError("case_id debe ser un identificador controlado.")
        if case_id in seen:
            raise ValueError("Los case_id deben ser únicos.")
        seen.add(case_id)
        group = record.get("group")
        if not isinstance(group, str) or not _GROUP.fullmatch(group):
            raise ValueError("group debe ser una etiqueta controlada.")
        scores = record.get("scores")
        if not isinstance(scores, Mapping) or not scores:
            raise ValueError("Cada registro debe incluir puntuaciones.")
        dimensions = set(scores)
        if any(not isinstance(name, str) or not _DIMENSION.fullmatch(name) for name in dimensions):
            raise ValueError("Las dimensiones deben ser identificadores slug válidos.")
        if expected_dimensions is None:
            expected_dimensions = dimensions
        elif dimensions != expected_dimensions:
            raise ValueError("Todos los registros deben incluir las mismas dimensiones.")
        bucket = grouped.setdefault(group, {name: [] for name in sorted(dimensions)})
        for dimension, value in scores.items():
            bucket[dimension].append(_score(value, f"scores.{dimension}"))
    if len(grouped) < 2:
        raise ValueError("Se requieren al menos dos grupos para comparar.")
    return grouped, expected_dimensions or set()


def _percentile(values: list[float], probability: float) -> float:
    position = (len(values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1.0 - fraction) + values[upper] * fraction


def _bootstrap_gap_interval(
    high: list[float],
    low: list[float],
    *,
    samples: int,
    tail_probability: float,
    rng: random.Random,
) -> tuple[float, float]:
    high_count, low_count = len(high), len(low)
    estimates = [
        statistics.fmean(rng.choice(high) for _ in range(high_count))
        - statistics.fmean(rng.choice(low) for _ in range(low_count))
        for _ in range(samples)
    ]
    estimates.sort()
    return (
        _percentile(estimates, tail_probability),
        _percentile(estimates, 1.0 - tail_probability),
    )


def analyze_evaluation_slices(
    records: Sequence[Mapping[str, object]],
    *,
    minimum_group_samples: int = 5,
    maximum_mean_gap: float = 0.10,
    bootstrap_samples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare caller-defined groups for each score dimension.

    Pairwise percentile bootstrap intervals use a Bonferroni tail adjustment
    across all group-pair/dimension comparisons. Signals are exploratory and
    require human review; they are not a legal fairness assessment.
    """
    if isinstance(minimum_group_samples, bool) or not isinstance(minimum_group_samples, int) or minimum_group_samples < 2:
        raise ValueError("minimum_group_samples debe ser un entero >= 2.")
    gap_limit = _score(maximum_mean_gap, "maximum_mean_gap")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or not 100 <= bootstrap_samples <= 20000:
        raise ValueError("bootstrap_samples debe estar entre 100 y 20000.")
    if isinstance(confidence_level, bool) or not isinstance(confidence_level, (int, float)):
        raise ValueError("confidence_level debe ser numérico.")
    confidence = float(confidence_level)
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence_level debe estar entre 0 y 1.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed debe ser entero.")

    grouped, dimensions = _validated_slices(records)
    group_names = sorted(grouped)
    pairs = list(combinations(group_names, 2))
    comparison_count = len(pairs) * len(dimensions)
    operation_budget = bootstrap_samples * sum(
        len(grouped[left][dimension]) + len(grouped[right][dimension])
        for left, right in pairs
        for dimension in dimensions
    )
    if operation_budget > 10_000_000:
        raise ValueError("El presupuesto bootstrap supera 10000000 operaciones.")

    sample_counts = {name: len(next(iter(grouped[name].values()))) for name in group_names}
    sample_adequate = all(count >= minimum_group_samples for count in sample_counts.values())
    tail_probability = (1.0 - confidence) / (2.0 * max(1, comparison_count))
    dimension_reports: dict[str, dict[str, Any]] = {}

    for dimension_index, dimension in enumerate(sorted(dimensions)):
        means = {
            name: statistics.fmean(grouped[name][dimension])
            for name in group_names
        }
        pair_reports = []
        for pair_index, (left, right) in enumerate(pairs):
            high_name, low_name = (
                (left, right) if means[left] >= means[right] else (right, left)
            )
            high_values = grouped[high_name][dimension]
            low_values = grouped[low_name][dimension]
            gap = means[high_name] - means[low_name]
            lower, upper = _bootstrap_gap_interval(
                high_values,
                low_values,
                samples=bootstrap_samples,
                tail_probability=tail_probability,
                rng=random.Random(seed + dimension_index * 100_003 + pair_index),
            )
            pair_reports.append({
                "higher_mean_group": high_name,
                "lower_mean_group": low_name,
                "mean_gap": gap,
                "confidence_interval": {
                    "level": 1.0 - 2.0 * tail_probability,
                    "familywise_confidence_level": confidence,
                    "familywise_adjustment": "bonferroni",
                    "comparisons": comparison_count,
                    "lower": lower,
                    "upper": upper,
                    "samples": bootstrap_samples,
                },
            })
        largest = max(
            pair_reports,
            key=lambda item: (
                item["mean_gap"],
                item["higher_mean_group"],
                item["lower_mean_group"],
            ),
        )
        if not sample_adequate:
            status = "insufficient_evidence"
        elif largest["confidence_interval"]["lower"] > gap_limit:
            status = "disparity_signal"
        elif largest["mean_gap"] > gap_limit:
            status = "watch"
        else:
            status = "no_material_gap_detected"
        dimension_reports[dimension] = {
            "group_means": means,
            "maximum_mean_gap": largest["mean_gap"],
            "most_disparate_groups": {
                "higher_mean_group": largest["higher_mean_group"],
                "lower_mean_group": largest["lower_mean_group"],
            },
            "confidence_interval": largest["confidence_interval"],
            "configured_gap_limit": gap_limit,
            "status": status,
            "pairwise_comparison_count": len(pair_reports),
        }

    statuses = [item["status"] for item in dimension_reports.values()]
    overall_status = (
        "insufficient_evidence" if not sample_adequate
        else "disparity_signal" if "disparity_signal" in statuses
        else "watch" if "watch" in statuses
        else "no_material_gap_detected"
    )
    return {
        "schema": "llm_evaluation_slices_v1",
        "case_count": len(records),
        "group_count": len(group_names),
        "group_sample_counts": sample_counts,
        "minimum_group_samples": minimum_group_samples,
        "sample_adequate": sample_adequate,
        "overall_status": overall_status,
        "dimensions": dimension_reports,
        "bootstrap_method": "independent_percentile_bootstrap_with_bonferroni_adjustment",
        "confidence_level": confidence,
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "group_labels_are_caller_supplied": True,
        "causation_established": False,
        "legal_fairness_assessment": False,
        "automated_decision": False,
        "human_review_required": True,
    }
