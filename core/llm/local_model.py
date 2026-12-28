"""Inspection and safe loading policy for local Hugging Face model assets."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}


def inspect_local_model(model_dir: str | Path) -> dict[str, Any]:
    """Inspect model metadata and weight files without deserializing weights."""
    root = Path(model_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"La ruta del modelo no es un directorio: {root}")
    config_path = root / "config.json"
    if not config_path.is_file() or config_path.is_symlink():
        raise FileNotFoundError("El modelo local requiere un config.json regular.")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"config.json no es válido: {error}") from error
    if not isinstance(config, dict):
        raise ValueError("config.json debe contener un objeto JSON.")
    weight_files = []
    total_bytes = 0
    for current, dirs, names in __import__("os").walk(root, followlinks=False):
        current_path = Path(current)
        dirs[:] = [name for name in dirs if not (current_path / name).is_symlink()]
        for name in names:
            path = current_path / name
            if path.is_symlink() or path.suffix.lower() not in _WEIGHT_SUFFIXES or not path.is_file():
                continue
            size = path.stat().st_size
            weight_files.append({"path": path.relative_to(root).as_posix(), "size_bytes": size})
            total_bytes += size
    weight_files.sort(key=lambda item: item["path"])
    if not weight_files:
        raise FileNotFoundError("No se encontraron archivos de pesos locales compatibles.")
    return {
        "schema_version": 1,
        "model_dir_name": root.name,
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures", []),
        "hidden_size": config.get("hidden_size") or config.get("n_embd"),
        "num_hidden_layers": config.get("num_hidden_layers") or config.get("n_layer"),
        "vocab_size": config.get("vocab_size"),
        "num_parameters": config.get("num_parameters") or config.get("num_params") or config.get("parameter_count"),
        "weight_files": weight_files,
        "weight_bytes": total_bytes,
        "config_file": "config.json",
        "remote_code_execution": False,
        "weights_deserialized": False,
    }


def load_local_tokenizer(model_dir: str | Path):
    """Load tokenizer files strictly from disk, without remote code or downloads."""
    root = Path(model_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError("Instala transformers para cargar tokenizadores locales.") from error
    return AutoTokenizer.from_pretrained(
        str(root), local_files_only=True, trust_remote_code=False
    )
