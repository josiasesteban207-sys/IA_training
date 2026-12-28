"""Paired lexical comparison of baseline and candidate LLM outputs."""
from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from core.llm.evaluation import evaluate_text_pairs, tokenize_text


def _per_case_f1(prediction: str, reference: str) -> float:
    predicted = Counter(tokenize_text(prediction))
    expected = Counter(tokenize_text(reference))
    overlap = sum((predicted & expected).values())
    precision = overlap / sum(predicted.values()) if predicted else 0.0
    recall = overlap / sum(expected.values()) if expected else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def compare_benchmark_outputs(
    baseline_predictions: Sequence[str],
    candidate_predictions: Sequence[str],
    references: Sequence[str],
) -> dict[str, Any]:
    """Compare paired outputs using lexical metrics; never promote or deploy.

    The order of all three sequences must match the same held-out cases.
    Per-case scores are numeric only; no prompts or generated text are retained.
    """
    values = (baseline_predictions, candidate_predictions, references)
    if any(isinstance(item, (str, bytes)) for item in values):
        raise TypeError("Las entradas deben ser secuencias de textos.")
    if not references or any(len(item) != len(references) for item in values[:2]):
        raise ValueError("Baseline, candidato y referencias deben tener igual longitud no vacía.")
    if any(not isinstance(text, str) for sequence in values for text in sequence):
        raise TypeError("Todos los elementos deben ser texto.")

    baseline = evaluate_text_pairs(baseline_predictions, references)
    candidate = evaluate_text_pairs(candidate_predictions, references)
    baseline_scores = [
        _per_case_f1(prediction, reference)
        for prediction, reference in zip(baseline_predictions, references)
    ]
    candidate_scores = [
        _per_case_f1(prediction, reference)
        for prediction, reference in zip(candidate_predictions, references)
    ]
    deltas = [new - old for old, new in zip(baseline_scores, candidate_scores)]
    return {
        "case_count": len(references),
        "baseline": baseline,
        "candidate": candidate,
        "baseline_token_f1_macro": sum(baseline_scores) / len(baseline_scores),
        "candidate_token_f1_macro": sum(candidate_scores) / len(candidate_scores),
        "per_case_token_f1_deltas": deltas,
        "metric_scope": "lexical_only",
        "semantic_quality_assessed": False,
        "human_review_required": True,
        "promotion_performed": False,
        "deployment_performed": False,
    }

def _percentile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def bootstrap_paired_delta(
    deltas: Sequence[float],
    *,
    samples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
    min_improvement: float = 0.0,
) -> dict[str, Any]:
    """Estimate a paired percentile interval for candidate-minus-baseline macro F1.

    This is a descriptive resampling interval, not a guarantee of generalization.
    The lower bound must exceed min_improvement for review eligibility.
    """
    import math
    import random

    if isinstance(deltas, (str, bytes)) or not deltas:
        raise ValueError("deltas debe ser una secuencia numérica no vacía.")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in deltas):
        raise ValueError("Todos los deltas deben ser números finitos.")
    if isinstance(samples, bool) or not isinstance(samples, int) or not 100 <= samples <= 50000:
        raise ValueError("samples debe estar entre 100 y 50000.")
    if not isinstance(confidence_level, (int, float)) or isinstance(confidence_level, bool) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level debe estar entre 0 y 1.")
    if not isinstance(min_improvement, (int, float)) or isinstance(min_improvement, bool) or not math.isfinite(float(min_improvement)) or min_improvement < 0:
        raise ValueError("min_improvement debe ser un número finito no negativo.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed debe ser entero.")
    if samples * len(deltas) > 10_000_000:
        raise ValueError("El producto samples × casos supera el presupuesto de cómputo de bootstrap.")

    values = [float(value) for value in deltas]
    rng = random.Random(seed)
    means = [
        sum(rng.choice(values) for _ in values) / len(values)
        for _ in range(samples)
    ]
    means.sort()
    alpha = (1.0 - float(confidence_level)) / 2.0
    lower = _percentile(means, alpha)
    upper = _percentile(means, 1.0 - alpha)
    observed = sum(values) / len(values)
    eligible = lower > float(min_improvement)
    return {
        "observed_mean_delta": observed,
        "confidence_level": float(confidence_level),
        "interval_method": "paired_percentile_bootstrap",
        "ci_lower": lower,
        "ci_upper": upper,
        "bootstrap_samples": samples,
        "seed": seed,
        "min_improvement": float(min_improvement),
        "eligible_for_human_review": eligible,
        "human_review_required": True,
        "promotion_performed": False,
        "deployment_performed": False,
    }


def compare_benchmark_outputs_with_confidence(
    baseline_predictions: Sequence[str],
    candidate_predictions: Sequence[str],
    references: Sequence[str],
    *,
    bootstrap_samples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
    min_improvement: float = 0.0,
) -> dict[str, Any]:
    """Run paired lexical evaluation and attach a deterministic bootstrap interval."""
    report = compare_benchmark_outputs(baseline_predictions, candidate_predictions, references)
    report["paired_delta_confidence"] = bootstrap_paired_delta(
        report["per_case_token_f1_deltas"],
        samples=bootstrap_samples,
        confidence_level=confidence_level,
        seed=seed,
        min_improvement=min_improvement,
    )
    report["status"] = (
        "eligible_for_human_review"
        if report["paired_delta_confidence"]["eligible_for_human_review"]
        else "insufficient_evidence"
    )
    return report
