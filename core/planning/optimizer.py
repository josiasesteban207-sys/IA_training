"""Generate bounded optimization proposals; never apply them automatically."""
from __future__ import annotations

from typing import Any


_ALLOWED_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64)


def propose_training_config(
    current: dict[str, Any],
    observed: dict[str, Any],
    *,
    approval_granted: bool = False,
) -> dict[str, Any]:
    """Suggest one conservative config candidate, without launching training."""
    current_batch = current.get("batch_size", 16)
    if isinstance(current_batch, bool) or not isinstance(current_batch, int) or current_batch not in _ALLOWED_BATCH_SIZES:
        raise ValueError("batch_size actual debe pertenecer a la escala admitida.")
    peak_vram = observed.get("cuda_peak_allocated_bytes")
    free_ram = observed.get("system_ram_available_min_bytes")
    proposal = dict(current)
    reasons: list[str] = []
    if isinstance(peak_vram, int) and peak_vram > 0:
        # A measured run near a device's memory ceiling is not inferred from
        # allocated memory alone. Reduce only when the caller supplies a
        # documented pressure signal.
        pressure = observed.get("cuda_memory_pressure")
        if pressure is True and current_batch > 1:
            proposal["batch_size"] = max(size for size in _ALLOWED_BATCH_SIZES if size < current_batch)
            reasons.append("Reducir batch_size por señal explícita de presión de VRAM.")
    if observed.get("system_memory_pressure") is True and current_batch > 1:
        proposal["batch_size"] = min(
            proposal.get("batch_size", current_batch),
            max(size for size in _ALLOWED_BATCH_SIZES if size < current_batch),
        )
        reasons.append("Reducir batch_size por señal explícita de presión de RAM.")
    if not reasons:
        reasons.append("No hay señales de presión suficientes para justificar cambios.")
    changed = {key: value for key, value in proposal.items() if current.get(key) != value}
    return {
        "current_config": dict(current),
        "proposed_config": proposal,
        "changes": changed,
        "reasons": reasons,
        "requires_user_approval": bool(changed),
        "approval_granted": bool(approval_granted),
        "applied": False,
        "execution_started": False,
        "note": "La aprobación registrada aquí no ejecuta ni aplica cambios; se requiere una nueva solicitud de entrenamiento aprobada.",
    }
