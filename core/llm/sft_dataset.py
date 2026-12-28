"""Local conversational dataset tokenization for causal-LM fine-tuning."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_sft_examples(
    jsonl_path: str | Path,
    tokenizer: Any,
    *,
    max_length: int = 1024,
    max_records: int | None = None,
) -> list[dict[str, list[int]]]:
    """Render validated conversations with the tokenizer chat template.

    The returned records contain token IDs only. This initial version trains on
    the complete rendered conversation; role-specific loss masking is deferred.
    """
    from core.llm.chat_dataset import inspect_chat_jsonl

    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 8:
        raise ValueError("max_length debe ser un entero >= 8.")
    inspect_chat_jsonl(jsonl_path, max_records=max_records)
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("El tokenizador local debe definir chat_template.")
    examples = []
    with Path(jsonl_path).open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row["messages"]
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False
            )
            if hasattr(rendered, "tolist"):
                rendered = rendered.tolist()
            if not isinstance(rendered, list) or not rendered:
                raise ValueError("La plantilla de chat produjo una secuencia vacía.")
            ids = [int(token) for token in rendered[:max_length]]
            if len(ids) >= 2:
                examples.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
            if max_records is not None and len(examples) >= max_records:
                break
    if not examples:
        raise ValueError("No se generaron ejemplos tokenizados utilizables.")
    return examples


def make_causal_lm_collator(tokenizer: Any):
    """Create a padding collator that masks padding tokens from the loss."""
    import torch

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("El tokenizador necesita pad_token_id para crear lotes.")
    def collate(features):
        width = max(len(item["input_ids"]) for item in features)
        input_ids, attention, labels = [], [], []
        for item in features:
            count = width - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * count)
            attention.append(item["attention_mask"] + [0] * count)
            labels.append(item["input_ids"] + [-100] * count)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate
