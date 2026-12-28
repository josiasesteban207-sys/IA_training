"""Strict local-only loading for causal language models."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def load_local_causal_lm(model_dir: str | Path, *, device: str = "auto") -> tuple[Any, Any]:
    """Load config and causal LM weights only from a user-selected local folder.

    Remote code, network downloads and implicit model discovery are disabled.
    """
    root = Path(model_dir).expanduser().resolve(strict=True)
    if not root.is_dir() or not (root / "config.json").is_file():
        raise ValueError("Se requiere un directorio local con config.json.")
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as error:
        raise RuntimeError("Instala torch y transformers para cargar un LLM.") from error

    config = AutoConfig.from_pretrained(
        str(root), local_files_only=True, trust_remote_code=False
    )
    if not getattr(config, "is_decoder", False) and not getattr(config, "is_encoder_decoder", False):
        raise ValueError("La configuración no declara una arquitectura generativa compatible.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"}:
        raise ValueError("device debe ser 'auto', 'cpu' o 'cuda'.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero PyTorch no detecta una GPU utilizable.")

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(root),
        config=config,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    return model, config
