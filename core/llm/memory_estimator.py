"""Transparent first-order memory estimates for LoRA/QLoRA planning."""
from __future__ import annotations

import math
from typing import Any


def estimate_lora_memory(
    *,
    num_parameters: int,
    hidden_size: int,
    num_layers: int,
    sequence_length: int,
    batch_size: int,
    gradient_accumulation_steps: int = 1,
    lora_rank: int = 8,
    target_modules_per_layer: int = 4,
    quantization: str = "none",
    safety_factor: float = 1.5,
) -> dict[str, Any]:
    """Estimate planning ranges; this is not a runtime guarantee or preflight."""
    integers = {
        "num_parameters": num_parameters, "hidden_size": hidden_size,
        "num_layers": num_layers, "sequence_length": sequence_length,
        "batch_size": batch_size, "gradient_accumulation_steps": gradient_accumulation_steps,
        "lora_rank": lora_rank, "target_modules_per_layer": target_modules_per_layer,
    }
    for name, value in integers.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} debe ser un entero positivo.")
    if quantization not in {"none", "4bit"}:
        raise ValueError("quantization debe ser 'none' o '4bit'.")
    if isinstance(safety_factor, bool) or not isinstance(safety_factor, (int, float)) or not math.isfinite(float(safety_factor)) or safety_factor < 1:
        raise ValueError("safety_factor debe ser finito y >= 1.")

    # Approximate LoRA matrices per target linear module: A(in, r) + B(r, out).
    # The estimate assumes hidden_size for both dimensions of each target module.
    trainable = 2 * lora_rank * hidden_size * target_modules_per_layer * num_layers
    base_bytes_per_parameter = 0.5 if quantization == "4bit" else 2.0
    base_weights = int(num_parameters * base_bytes_per_parameter)
    quant_metadata = int(num_parameters * 0.1) if quantization == "4bit" else 0
    adapter_weights = trainable * 2
    gradients = trainable * 2
    optimizer_states = trainable * 8
    # Coarse activation proxy, deliberately labeled as an approximation.
    activations = batch_size * sequence_length * hidden_size * num_layers * 4 * 2
    subtotal = base_weights + quant_metadata + adapter_weights + gradients + optimizer_states + activations
    recommended = math.ceil(subtotal * float(safety_factor))
    return {
        "method": "lora" if quantization == "none" else "qlora_4bit",
        "estimated_trainable_parameters": trainable,
        "base_weights_bytes": base_weights,
        "quantization_metadata_bytes": quant_metadata,
        "adapter_weights_bytes": adapter_weights,
        "gradient_bytes": gradients,
        "optimizer_state_bytes": optimizer_states,
        "activation_proxy_bytes": activations,
        "subtotal_bytes": subtotal,
        "safety_factor": float(safety_factor),
        "recommended_memory_bytes": recommended,
        "effective_batch_size": batch_size * gradient_accumulation_steps,
        "estimate_quality": "rough_planning_only",
        "assumptions": [
            "Base weights use 16-bit storage for LoRA or a 4-bit payload plus metadata proxy for QLoRA.",
            "Adapter dimensions assume hidden_size for each configured target module.",
            "Activation proxy omits architecture-specific attention, optimizer and kernel workspace details.",
            "Actual peak memory must be measured with a representative pilot on the selected hardware.",
        ],
    }
