"""Fail-closed checks for user-declared LLM resource budgets."""
from __future__ import annotations

from typing import Any

from core.runtime.execution import ResourceLimits


def enforce_llm_resource_limits(
    plan: dict[str, Any],
    limits: ResourceLimits,
    *,
    max_output_bytes: int | None = None,
    device: str = "cpu",
) -> None:
    """Reject a plan that exceeds an explicitly configured resource limit."""
    if limits.max_runtime_seconds is not None:
        raise NotImplementedError("El límite de tiempo de pared aún no puede imponerse de forma segura en Trainer.")
    if device == "cuda" and limits.max_gpu_count < 1:
        raise PermissionError("Preflight LLM bloqueado: el presupuesto no permite usar GPU.")
    estimated_memory = plan.get("estimated_peak_memory_bytes")
    if limits.max_memory_mb is not None:
        if estimated_memory is None:
            raise RuntimeError("No se puede verificar max_memory_mb: la memoria estimada es desconocida.")
        allowed = limits.max_memory_mb * 1024 ** 2
        if estimated_memory > allowed:
            raise MemoryError(
                f"Preflight LLM bloqueado: requiere aproximadamente {estimated_memory / 1024**2:.0f} MiB "
                f"y el límite es {limits.max_memory_mb} MiB."
            )
    if limits.max_storage_mb is not None:
        required = max_output_bytes if max_output_bytes is not None else plan.get("estimated_output_bytes")
        if required is None:
            raise RuntimeError("No se puede verificar max_storage_mb: el tamaño del artefacto es desconocido.")
        allowed = limits.max_storage_mb * 1024 ** 2
        if required > allowed:
            raise OSError(
                f"Preflight LLM bloqueado: el artefacto estimado requiere {required / 1024**2:.0f} MiB "
                f"y el límite es {limits.max_storage_mb} MiB."
            )
    if plan.get("status") == "blocked":
        reasons = plan.get("reasons", ["Recursos insuficientes."])
        message = "; ".join(reasons)
        if any("espacio" in reason.lower() or "artefacto" in reason.lower() for reason in reasons):
            raise OSError(message)
        raise MemoryError(message)
