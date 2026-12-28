"""Conservative resource preflight for local LoRA fine-tuning."""
from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

from core.llm.local_model import inspect_local_model
from core.llm.memory_estimator import estimate_lora_memory

_GIB = 1024 ** 3
_MIB = 1024 ** 2


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} debe ser un entero positivo.")
    return value


def _available_ram() -> int | None:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except (ImportError, OSError, AttributeError):
        return None


def _available_cuda() -> tuple[int, int] | None:
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return int(free), int(total)
    except (ImportError, RuntimeError, OSError):
        return None
    return None


def build_llm_resource_plan(
    model_dir: str | Path,
    config: dict[str, Any],
    *,
    device: str = "auto",
    ram_available_bytes: int | None = None,
    cuda_memory: tuple[int, int] | None = None,
    storage_free_bytes: int | None = None,
    memory_reserve_fraction: float = 0.20,
    storage_reserve_bytes: int = 1 * _GIB,
) -> dict[str, Any]:
    """Inspect a local model and compare conservative estimates with capacity.

    This is a preflight estimate, not a guarantee. It never loads model weights,
    starts training, changes limits, or modifies files.
    """
    if isinstance(memory_reserve_fraction, bool) or not isinstance(memory_reserve_fraction, (int, float)) or not math.isfinite(float(memory_reserve_fraction)) or not 0 <= memory_reserve_fraction < 0.8:
        raise ValueError("memory_reserve_fraction debe ser finito y estar entre 0 y 0.8.")
    if isinstance(storage_reserve_bytes, bool) or not isinstance(storage_reserve_bytes, int) or storage_reserve_bytes < 0:
        raise ValueError("storage_reserve_bytes no puede ser negativo.")
    model = inspect_local_model(model_dir)
    if device == "auto":
        cuda_memory = cuda_memory if cuda_memory is not None else _available_cuda()
        device = "cuda" if cuda_memory is not None else "cpu"
    if device not in {"cpu", "cuda"}:
        raise ValueError("El preflight LLM admite cpu o cuda.")
    if device == "cuda" and cuda_memory is None:
        cuda_memory = _available_cuda()
    if ram_available_bytes is None:
        ram_available_bytes = _available_ram()
    destination = Path(str(config.get("artifact_dir", model_dir))).expanduser()
    if storage_free_bytes is None:
        try:
            storage_target = destination.parent
            while not storage_target.exists() and storage_target != storage_target.parent:
                storage_target = storage_target.parent
            storage_free_bytes = int(shutil.disk_usage(storage_target).free)
        except OSError:
            storage_free_bytes = None

    num_parameters = config.get("num_parameters")
    if num_parameters is None:
        num_parameters = model.get("num_parameters")
    parameter_source = "model_config"
    if num_parameters is None:
        # Serialized file size is only a rough proxy; shard metadata/quantization
        # and tied weights can make it differ materially from parameter count.
        num_parameters = max(1, int(model["weight_bytes"] // 2))
        parameter_source = "weight_size_fp16_proxy"
    num_parameters = _positive_int(num_parameters, "num_parameters")
    hidden_size = model.get("hidden_size")
    num_layers = model.get("num_hidden_layers")
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0 or isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers <= 0:
        return {
            "status": "review_required",
            "reason": "El config del modelo no declara hidden_size y num_hidden_layers válidos.",
            "device": device,
            "model": model,
            "parameter_count_source": parameter_source,
            "estimated_peak_memory_bytes": None,
            "available_memory_bytes": ram_available_bytes if device == "cpu" else (cuda_memory[0] if cuda_memory else None),
            "estimated_output_bytes": None,
            "available_storage_bytes": storage_free_bytes,
            "estimate_quality": "insufficient_model_metadata",
            "training_started": False,
        }

    estimate = estimate_lora_memory(
        num_parameters=num_parameters,
        hidden_size=hidden_size,
        num_layers=num_layers,
        sequence_length=_positive_int(config.get("max_length", 1024), "max_length"),
        batch_size=_positive_int(config.get("batch_size", 1), "batch_size"),
        gradient_accumulation_steps=_positive_int(config.get("gradient_accumulation_steps", 1), "gradient_accumulation_steps"),
        lora_rank=_positive_int(config.get("lora_rank", 8), "lora_rank"),
        target_modules_per_layer=_positive_int(config.get("target_modules_per_layer", len(config.get("target_modules", [])) or 1), "target_modules_per_layer"),
        quantization="none",
        safety_factor=2.0,
    )
    required_memory = int(estimate["recommended_memory_bytes"])
    if device == "cpu":
        # Loader uses FP32 on CPU while the estimator's base-weight component
        # assumes FP16. Add the missing base-weight half.
        required_memory += int(num_parameters * 2)
        available_memory = ram_available_bytes
        memory_source = "system_ram_available"
    else:
        available_memory = cuda_memory[0] if cuda_memory else None
        memory_source = "cuda_free_memory"
    usable_memory = int(available_memory * (1 - memory_reserve_fraction)) if available_memory is not None else None
    trainable = int(estimate["estimated_trainable_parameters"])
    estimated_output = max(64 * _MIB, trainable * 2 + 16 * _MIB)
    usable_storage = max(0, storage_free_bytes - storage_reserve_bytes) if storage_free_bytes is not None else None

    reasons = []
    if available_memory is None:
        reasons.append("No fue posible leer la memoria disponible del dispositivo.")
    elif required_memory > usable_memory:
        reasons.append("La memoria estimada supera la capacidad utilizable con la reserva configurada.")
    if storage_free_bytes is None:
        reasons.append("No fue posible leer el espacio libre del destino.")
    elif estimated_output > usable_storage:
        reasons.append("El artefacto estimado supera el espacio utilizable del destino.")
    status = "blocked" if reasons and any("supera" in reason for reason in reasons) else ("review_required" if reasons else "ready_with_caution")

    return {
        "status": status,
        "reasons": reasons,
        "device": device,
        "model": {
            "model_dir_name": model["model_dir_name"],
            "model_type": model.get("model_type"),
            "weight_bytes": model["weight_bytes"],
            "hidden_size": hidden_size,
            "num_hidden_layers": num_layers,
        },
        "parameter_count": num_parameters,
        "parameter_count_source": parameter_source,
        "estimated_peak_memory_bytes": required_memory,
        "available_memory_bytes": available_memory,
        "usable_memory_bytes": usable_memory,
        "memory_source": memory_source,
        "estimated_output_bytes": estimated_output,
        "available_storage_bytes": storage_free_bytes,
        "usable_storage_bytes": usable_storage,
        "estimate": estimate,
        "estimate_quality": "rough_planning_only",
        "memory_reserve_fraction": memory_reserve_fraction,
        "storage_reserve_bytes": storage_reserve_bytes,
        "training_started": False,
        "automatic_changes": False,
    }
