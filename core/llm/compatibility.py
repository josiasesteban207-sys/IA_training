"""Fail-closed compatibility checks for local causal models and LoRA adapters."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def validate_model_tokenizer_compatibility(model: Any, tokenizer: Any) -> dict[str, Any]:
    """Validate vocabulary and special-token IDs against model input embeddings."""
    embeddings = model.get_input_embeddings()
    if embeddings is None or not hasattr(embeddings, "weight"):
        raise ValueError("El modelo no expone embeddings de entrada verificables.")
    embedding_rows = int(embeddings.weight.shape[0])
    tokenizer_length = len(tokenizer)
    if tokenizer_length < 1 or tokenizer_length > embedding_rows:
        raise ValueError(
            f"El tokenizador requiere {tokenizer_length} filas, pero el modelo tiene {embedding_rows}."
        )
    special_ids = {}
    for name in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        value = getattr(tokenizer, name, None)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= embedding_rows:
                raise ValueError(f"{name}={value!r} está fuera del vocabulario del modelo.")
            special_ids[name] = value
    model_config = getattr(model, "config", None)
    model_vocab = getattr(model_config, "vocab_size", None)
    if isinstance(model_vocab, int) and model_vocab > embedding_rows:
        raise ValueError("config.vocab_size supera el tamaño real de los embeddings.")
    return {
        "compatible": True,
        "tokenizer_length": tokenizer_length,
        "model_embedding_rows": embedding_rows,
        "model_config_vocab_size": model_vocab,
        "special_token_ids": special_ids,
    }


def inspect_lora_adapter(adapter_dir: str | Path) -> dict[str, Any]:
    """Read PEFT adapter metadata only; never load code or tensor files."""
    root = Path(adapter_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    config_path = root / "adapter_config.json"
    if not config_path.is_file() or config_path.is_symlink():
        raise FileNotFoundError("El adaptador requiere adapter_config.json regular.")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("adapter_config.json no es JSON válido.") from error
    if not isinstance(config, dict):
        raise ValueError("adapter_config.json debe contener un objeto JSON.")
    if str(config.get("task_type", "")).upper() != "CAUSAL_LM":
        raise ValueError("El adaptador no declara task_type=CAUSAL_LM.")
    if str(config.get("peft_type", "")).upper() != "LORA":
        raise ValueError("El adaptador no declara peft_type=LORA.")
    targets = config.get("target_modules")
    if not isinstance(targets, (list, tuple, set)) or not targets:
        raise ValueError("El adaptador no declara target_modules.")
    base = config.get("base_model_name_or_path")
    if not isinstance(base, str) or not base.strip():
        raise ValueError("El adaptador no declara el modelo base.")
    return {
        "adapter_dir_name": root.name,
        "task_type": "CAUSAL_LM",
        "peft_type": "LORA",
        "base_model_name_or_path": base,
        "target_modules": sorted(str(item) for item in targets),
        "r": config.get("r"),
        "revision": config.get("revision"),
        "metadata_only": True,
    }


def validate_adapter_base_compatibility(adapter_info: dict[str, Any], model_config: Any) -> dict[str, Any]:
    """Compare declared adapter base identity with local model architecture metadata."""
    model_type = getattr(model_config, "model_type", None)
    architectures = list(getattr(model_config, "architectures", None) or [])
    adapter_architectures = adapter_info.get("base_architectures")
    if adapter_architectures and architectures and not set(adapter_architectures).intersection(architectures):
        raise ValueError("La arquitectura declarada por el adaptador no coincide con el modelo base.")
    if adapter_info.get("base_model_type") and model_type and adapter_info["base_model_type"] != model_type:
        raise ValueError("model_type del adaptador no coincide con el modelo base.")
    return {
        "compatible": True,
        "model_type": model_type,
        "architectures": architectures,
        "base_path_declared": bool(adapter_info.get("base_model_name_or_path")),
        "identity_note": "La ruta declarada no demuestra por sí sola identidad binaria del modelo.",
    }
