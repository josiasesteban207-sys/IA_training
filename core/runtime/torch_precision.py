"""Reusable PyTorch precision and accelerator utilities.

The policy is shared by future ML/DL/LLM adapters. It never moves data or
models implicitly; callers remain responsible for placing them on a device.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import torch

Precision = Literal["auto", "float32", "float16", "bfloat16"]


@dataclass(frozen=True)
class TorchRuntimeConfig:
    device: torch.device
    requested_precision: Precision
    precision: Literal["float32", "float16", "bfloat16"]
    autocast_enabled: bool
    grad_scaler_enabled: bool


def resolve_precision(
    device: torch.device | str,
    requested: Precision = "auto",
) -> TorchRuntimeConfig:
    """Resolve a safe precision policy for a selected PyTorch device."""
    device = torch.device(device)
    if requested not in {"auto", "float32", "float16", "bfloat16"}:
        raise ValueError("Precisión no válida: usa auto, float32, float16 o bfloat16.")

    if requested == "auto":
        precision = "float16" if device.type == "cuda" else "float32"
    else:
        precision = requested

    if device.type != "cuda" and precision == "float16":
        raise ValueError("float16 automático/manual solo está habilitado para CUDA.")
    if device.type == "cuda" and precision == "bfloat16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("La GPU CUDA actual no declara soporte para bfloat16.")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Tipo de dispositivo no soportado: {device.type}.")
    if device.type == "mps" and precision == "bfloat16":
        raise ValueError("bfloat16 no está habilitado para MPS en esta política.")

    autocast_enabled = precision != "float32"
    scaler_enabled = device.type == "cuda" and precision == "float16"
    return TorchRuntimeConfig(
        device=device,
        requested_precision=requested,
        precision=precision,
        autocast_enabled=autocast_enabled,
        grad_scaler_enabled=scaler_enabled,
    )


def autocast_context(config: TorchRuntimeConfig):
    """Return the autocast context for a previously resolved runtime config."""
    if not config.autocast_enabled:
        return nullcontext()
    dtype = torch.float16 if config.precision == "float16" else torch.bfloat16
    return torch.autocast(device_type=config.device.type, dtype=dtype)


def create_grad_scaler(config: TorchRuntimeConfig):
    """Create a GradScaler only when CUDA float16 training needs it."""
    try:
        return torch.amp.GradScaler(
            "cuda",
            enabled=config.grad_scaler_enabled,
        )
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=config.grad_scaler_enabled)


def cuda_memory_snapshot(device: torch.device | str) -> dict[str, int] | None:
    """Return CUDA allocated/reserved bytes, or None for non-CUDA devices."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
    }
