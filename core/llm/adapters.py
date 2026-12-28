"""Explicit PEFT/LoRA adapter construction."""
from __future__ import annotations

from typing import Any, Sequence


def attach_lora_adapter(
    model: Any,
    *,
    target_modules: Sequence[str],
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
) -> Any:
    """Attach a LoRA adapter; target modules must be explicitly supplied."""
    if not target_modules or any(not isinstance(name, str) or not name.strip() for name in target_modules):
        raise ValueError("target_modules debe enumerar nombres explícitos.")
    for name, value in (("rank", rank), ("alpha", alpha)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} debe ser un entero positivo.")
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
        raise ValueError("dropout debe estar en el intervalo [0, 1).")
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as error:
        raise RuntimeError("Instala peft para habilitar LoRA.") from error
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=float(dropout),
        target_modules=list(dict.fromkeys(target_modules)),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    adapted = get_peft_model(model, config)
    if not any(parameter.requires_grad for parameter in adapted.parameters()):
        raise RuntimeError("PEFT no dejó parámetros entrenables.")
    return adapted
