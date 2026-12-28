"""Privacy-preserving summaries for tokenized SFT datasets."""
from __future__ import annotations

from typing import Any, Sequence


def summarize_sft_examples(examples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize sequence and assistant-mask coverage without retaining text."""
    if not examples:
        raise ValueError("Se requiere al menos un ejemplo SFT.")
    lengths = []
    total_tokens = assistant_tokens = truncated_examples = 0
    for index, example in enumerate(examples):
        ids = example.get("input_ids")
        mask = example.get("assistant_mask")
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"El ejemplo {index} no contiene input_ids válidos.")
        if not isinstance(mask, list) or len(mask) != len(ids):
            raise ValueError(f"El ejemplo {index} tiene assistant_mask ausente o desalineada.")
        if not any(mask):
            raise ValueError(f"El ejemplo {index} no contiene tokens del asistente.")
        length = len(ids)
        lengths.append(length)
        total_tokens += length
        assistant_tokens += sum(1 for value in mask if value == 1)
        truncated_examples += int(bool(example.get("was_truncated", False)))
    return {
        "sample_count": len(examples),
        "total_tokens": total_tokens,
        "assistant_tokens": assistant_tokens,
        "non_assistant_tokens": total_tokens - assistant_tokens,
        "assistant_token_fraction": assistant_tokens / total_tokens if total_tokens else 0.0,
        "mean_sequence_length": total_tokens / len(lengths),
        "min_sequence_length": min(lengths),
        "max_sequence_length": max(lengths),
        "truncated_examples": truncated_examples,
        "text_content_retained": False,
    }
