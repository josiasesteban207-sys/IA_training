"""Deterministic lexical evaluation for generated text; not semantic judging."""
from __future__ import annotations

from collections import Counter
import re
from typing import Any, Sequence

_TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


def tokenize_text(value: str) -> list[str]:
    """Normalize text into Unicode-aware lexical tokens."""
    if not isinstance(value, str):
        raise TypeError("value debe ser texto.")
    return _TOKEN_PATTERN.findall(value.casefold())


def _tokens(value: str) -> list[str]:
    """Backward-compatible internal alias."""
    return tokenize_text(value)


def evaluate_text_pairs(predictions: Sequence[str], references: Sequence[str]) -> dict[str, Any]:
    """Compute exact match and micro token F1 over paired text outputs."""
    if isinstance(predictions, (str, bytes)) or isinstance(references, (str, bytes)):
        raise TypeError("predictions y references deben ser secuencias de textos, no cadenas individuales.")
    if not predictions or len(predictions) != len(references):
        raise ValueError("predictions y references deben tener la misma longitud no vacía.")
    if any(not isinstance(value, str) for value in (*predictions, *references)):
        raise TypeError("Todas las predicciones y referencias deben ser texto.")
    exact = 0
    true_positive = predicted_total = reference_total = 0
    for prediction, reference in zip(predictions, references):
        if tokenize_text(prediction) == tokenize_text(reference):
            exact += 1
        predicted_tokens, reference_tokens = tokenize_text(prediction), tokenize_text(reference)
        overlap = sum((Counter(predicted_tokens) & Counter(reference_tokens)).values())
        true_positive += overlap
        predicted_total += len(predicted_tokens)
        reference_total += len(reference_tokens)
    precision = true_positive / predicted_total if predicted_total else 0.0
    recall = true_positive / reference_total if reference_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "sample_count": len(predictions),
        "exact_match": exact / len(predictions),
        "token_precision_micro": precision,
        "token_recall_micro": recall,
        "token_f1_micro": f1,
        "semantic_quality_assessed": False,
        "human_review_required": True,
    }
