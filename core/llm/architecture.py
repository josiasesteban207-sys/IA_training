"""Architecture introspection for local causal language models.

This module describes the loaded model; it does not alter its topology or weights.
"""
from __future__ import annotations

from typing import Any


_CONFIG_FIELDS = (
    "model_type", "architectures", "hidden_size", "n_embd",
    "num_hidden_layers", "n_layer", "num_attention_heads", "n_head",
    "num_key_value_heads", "intermediate_size", "n_inner",
    "max_position_embeddings", "n_positions", "vocab_size",
    "tie_word_embeddings",
)


def describe_transformer_architecture(model: Any) -> dict[str, Any]:
    """Return a JSON-safe structural summary and trainable-parameter counts."""
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("El modelo cargado no expone model.config.")
    values = {}
    for field in _CONFIG_FIELDS:
        value = getattr(config, field, None)
        if value is not None:
            if isinstance(value, (str, int, float, bool)):
                values[field] = value
            elif isinstance(value, (list, tuple)):
                values[field] = [str(item) for item in value]
    total = 0
    trainable = 0
    for parameter in model.parameters():
        count = int(parameter.numel())
        total += count
        if bool(parameter.requires_grad):
            trainable += count
    values.update({
        "schema_version": 1,
        "family": "decoder_transformer",
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
        "trainable_fraction": (trainable / total) if total else 0.0,
        "topology_modified": False,
        "weights_loaded_from_local_storage": True,
    })
    return values
