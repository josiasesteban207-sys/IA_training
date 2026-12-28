"""Paired lexical comparison of baseline and candidate LLM outputs."""
from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from core.llm.evaluation import evaluate_text_pairs, _tokens


def _per_case_f1(prediction: str, reference: str) -> float:
    predicted = Counter(_tokens(prediction))
    expected = Counter(_tokens(reference))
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
