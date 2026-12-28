"""Provider-neutral contracts shared by ML, DL and LLM training engines.

This module defines interfaces only. It deliberately does not import a concrete
training framework or start work as a side effect.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Protocol

from core.runtime.execution import ExecutionTarget


ModelFamily = Literal["ml", "dl", "llm"]
TrainingStatus = Literal["completed", "failed", "cancelled"]


@dataclass(frozen=True)
class TrainingRequest:
    """A single proposed experiment and its explicit authorization state."""

    experiment_id: str
    model_family: ModelFamily
    config: Mapping[str, object] = field(default_factory=dict)
    target: ExecutionTarget = field(default_factory=ExecutionTarget)
    approved: bool = False
    data_transfer_authorized: bool = False

    def __post_init__(self) -> None:
        if not self.experiment_id.strip():
            raise ValueError("experiment_id no puede estar vacío.")
        if self.model_family not in {"ml", "dl", "llm"}:
            raise ValueError("model_family debe ser ml, dl o llm.")

    def require_authorization(self) -> None:
        """Fail closed unless this experiment was explicitly approved."""
        if not self.approved:
            raise PermissionError(
                "Entrenamiento bloqueado: el usuario debe aprobar este experimento."
            )
        if self.target.mode == "remote" and not self.data_transfer_authorized:
            raise PermissionError(
                "Ejecución remota bloqueada: falta autorización explícita "
                "para transferir datos."
            )


@dataclass(frozen=True)
class TrainingResult:
    """Framework-independent summary returned by every training engine."""

    experiment_id: str
    model_family: ModelFamily
    status: TrainingStatus
    metrics: Mapping[str, float] = field(default_factory=dict)
    artifacts: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.experiment_id.strip():
            raise ValueError("experiment_id no puede estar vacío.")
        if self.status not in {"completed", "failed", "cancelled"}:
            raise ValueError("status de entrenamiento no válido.")
        if any(not isinstance(value, (int, float)) for value in self.metrics.values()):
            raise TypeError("Todas las métricas deben ser numéricas.")


class TrainingEngine(Protocol):
    """Adapter contract implemented by each model-family engine."""

    @property
    def family(self) -> ModelFamily:
        ...

    def validate(self, request: TrainingRequest) -> None:
        """Validate family-specific configuration without starting training."""
        ...

    def train(self, request: TrainingRequest) -> TrainingResult:
        """Execute one approved experiment and return a normalized result."""
        ...
