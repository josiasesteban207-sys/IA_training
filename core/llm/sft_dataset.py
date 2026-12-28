"""Local conversational dataset tokenization for causal-LM fine-tuning."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _as_list(value: Any, field: str) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list):
        raise ValueError(f"La plantilla no devolvió {field} como lista.")
    # A single conversation should produce one flat sequence, not a batch.
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError(f"La plantilla devolvió varias secuencias en {field}.")
        value = value[0]
    return [int(item) for item in value]


def build_sft_examples(
    jsonl_path: str | Path,
    tokenizer: Any,
    *,
    max_length: int = 1024,
    max_records: int | None = None,
) -> list[dict[str, list[int]]]:
    """Render chats and retain loss only on assistant-generation tokens.

    The tokenizer chat template must mark assistant spans with its
    `{% generation %}...{% endgeneration %}` blocks. If it cannot return
    assistant masks, this function fails closed rather than training on user
    or system messages by accident.
    """
    from core.llm.chat_dataset import inspect_chat_jsonl

    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 8:
        raise ValueError("max_length debe ser un entero >= 8.")
    if max_records is not None and (
        isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 1
    ):
        raise ValueError("max_records debe ser un entero positivo o None.")
    inspect_chat_jsonl(jsonl_path, max_records=max_records)
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("El tokenizador local debe definir chat_template.")

    examples = []
    with Path(jsonl_path).open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                rendered = tokenizer.apply_chat_template(
                    row["messages"],
                    tokenize=True,
                    add_generation_prompt=False,
                    return_dict=True,
                    return_assistant_tokens_mask=True,
                )
            except TypeError as error:
                raise RuntimeError(
                    "La versión de Transformers/tokenizer no admite "
                    "return_assistant_tokens_mask; actualiza Transformers "
                    "o usa un chat_template compatible."
                ) from error
            if not hasattr(rendered, "get"):
                raise ValueError("La plantilla debe devolver un resultado tipo mapping.")
            if "assistant_masks" not in rendered:
                raise ValueError(
                    "El chat_template no expone assistant_masks. Añade bloques "
                    "{% generation %}...{% endgeneration %} a los turnos assistant; "
                    "no se aplicará pérdida a toda la conversación como alternativa."
                )
            ids = _as_list(rendered.get("input_ids"), "input_ids")
            assistant_mask = _as_list(rendered.get("assistant_masks"), "assistant_masks")
            if not ids or len(ids) != len(assistant_mask):
                raise ValueError("input_ids y assistant_masks deben tener la misma longitud no vacía.")
            if any(mask not in (0, 1) for mask in assistant_mask):
                raise ValueError("assistant_masks solo puede contener valores 0 o 1.")
            was_truncated = len(ids) > max_length
            ids = ids[:max_length]
            assistant_mask = assistant_mask[:max_length]
            if len(ids) < 2:
                continue
            if not any(assistant_mask):
                raise ValueError(
                    "La plantilla no marcó tokens de respuesta del asistente en un ejemplo."
                )
            examples.append({
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "assistant_mask": assistant_mask,
                "was_truncated": was_truncated,
            })
            if max_records is not None and len(examples) >= max_records:
                break
    if not examples:
        raise ValueError("No se generaron ejemplos con tokens de asistente utilizables.")
    return examples


def make_causal_lm_collator(tokenizer: Any):
    """Pad batches and exclude both padding and non-assistant tokens from loss."""
    import torch

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("El tokenizador necesita pad_token_id para crear lotes.")

    def collate(features):
        width = max(len(item["input_ids"]) for item in features)
        input_ids, attention, labels = [], [], []
        for item in features:
            ids = item["input_ids"]
            mask = item.get("assistant_mask")
            if mask is None or len(mask) != len(ids):
                raise ValueError("Cada ejemplo debe incluir assistant_mask alineada con input_ids.")
            if not any(mask):
                raise ValueError("Cada ejemplo debe contener al menos un token del asistente.")
            count = width - len(ids)
            input_ids.append(ids + [pad_id] * count)
            attention.append(item.get("attention_mask", [1] * len(ids)) + [0] * count)
            labels.append([
                token if assistant else -100
                for token, assistant in zip(ids, mask)
            ] + [-100] * count)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate
