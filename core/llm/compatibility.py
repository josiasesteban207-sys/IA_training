"""Fail-closed compatibility checks and content fingerprints for local LLM assets."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

_MODEL_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}
_CONFIG_NAMES = {"config.json", "generation_config.json", "tokenizer_config.json", "special_tokens_map.json"}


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


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model_fingerprint(model_dir: str | Path) -> dict[str, Any]:
    """Hash local model weights and relevant config files without loading tensors."""
    root = Path(model_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    entries = []
    for current, dirs, names in __import__("os").walk(root, followlinks=False):
        current_path = Path(current)
        dirs[:] = sorted(name for name in dirs if not (current_path / name).is_symlink())
        for name in sorted(names):
            path = current_path / name
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix.lower() not in _MODEL_SUFFIXES and name not in _CONFIG_NAMES:
                continue
            entries.append({
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _hash_file(path),
            })
    entries.sort(key=lambda item: item["path"])
    if not any(Path(item["path"]).suffix.lower() in _MODEL_SUFFIXES for item in entries):
        raise FileNotFoundError("No se encontraron archivos de pesos locales para crear la huella.")
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {
        "schema_version": 1,
        "algorithm": "sha256",
        "file_count": len(entries),
        "files": entries,
        "fingerprint": sha256(canonical.encode("utf-8")).hexdigest(),
    }


def save_model_fingerprint(model_dir: str | Path, destination: str | Path) -> dict[str, Any]:
    """Write a deterministic model fingerprint beside an adapter artifact."""
    fingerprint = build_model_fingerprint(model_dir)
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    if target.exists():
        raise FileExistsError(f"La huella ya existe: {target}")
    try:
        temporary.write_text(
            json.dumps(fingerprint, ensure_ascii=False, sort_keys=True, indent=2) + "\\n",
            encoding="utf-8",
        )
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return fingerprint


def inspect_lora_adapter(adapter_dir: str | Path) -> dict[str, Any]:
    """Read PEFT adapter metadata only; never deserialize tensor files."""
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
    fingerprint_path = root / "base_model_fingerprint.json"
    fingerprint = None
    if fingerprint_path.is_file() and not fingerprint_path.is_symlink():
        try:
            fingerprint = json.loads(fingerprint_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("La huella del modelo base está dañada.") from error
        if not isinstance(fingerprint, dict) or fingerprint.get("schema_version") != 1:
            raise ValueError("La huella del modelo base tiene una versión no compatible.")
    return {
        "adapter_dir_name": root.name,
        "task_type": "CAUSAL_LM",
        "peft_type": "LORA",
        "base_model_name_or_path": base,
        "target_modules": sorted(str(item) for item in targets),
        "r": config.get("r"),
        "revision": config.get("revision"),
        "base_model_fingerprint": fingerprint,
        "metadata_only": True,
    }


def validate_adapter_base_compatibility(
    adapter_info: dict[str, Any],
    model_config: Any,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compare architecture and, when available, exact local base-model fingerprints."""
    model_type = getattr(model_config, "model_type", None)
    architectures = list(getattr(model_config, "architectures", None) or [])
    adapter_architectures = adapter_info.get("base_architectures")
    if adapter_architectures and architectures and not set(adapter_architectures).intersection(architectures):
        raise ValueError("La arquitectura declarada por el adaptador no coincide con el modelo base.")
    if adapter_info.get("base_model_type") and model_type and adapter_info["base_model_type"] != model_type:
        raise ValueError("model_type del adaptador no coincide con el modelo base.")
    fingerprint_status = "not_checked"
    expected = adapter_info.get("base_model_fingerprint")
    if model_dir is not None:
        if not isinstance(expected, dict) or not expected.get("fingerprint"):
            raise ValueError("El adaptador no contiene una huella verificable del modelo base.")
        actual = build_model_fingerprint(model_dir)
        if actual["fingerprint"] != expected["fingerprint"]:
            raise ValueError("La huella SHA-256 del modelo base no coincide con la del adaptador.")
        fingerprint_status = "matched"
    return {
        "compatible": True,
        "model_type": model_type,
        "architectures": architectures,
        "base_path_declared": bool(adapter_info.get("base_model_name_or_path")),
        "fingerprint_status": fingerprint_status,
    }
