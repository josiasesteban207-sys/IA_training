"""Explicit registry and authorization gate for training engines."""
from __future__ import annotations

from core.engines.contracts import ModelFamily, TrainingEngine, TrainingRequest, TrainingResult


class TrainingEngineRegistry:
    """Maps model families to engines without importing frameworks implicitly."""

    def __init__(self) -> None:
        self._engines: dict[ModelFamily, TrainingEngine] = {}

    def register(self, engine: TrainingEngine) -> None:
        family = engine.family
        if family not in {"ml", "dl", "llm"}:
            raise ValueError(f"Familia de modelo no soportada: {family!r}")
        if family in self._engines:
            raise ValueError(f"Ya existe un motor registrado para {family}.")
        self._engines[family] = engine

    def get(self, family: ModelFamily) -> TrainingEngine:
        try:
            return self._engines[family]
        except KeyError as error:
            raise LookupError(f"No hay un motor registrado para {family}.") from error

    def available_families(self) -> tuple[ModelFamily, ...]:
        return tuple(sorted(self._engines))

    def run(self, request: TrainingRequest) -> TrainingResult:
        """Validate approval and engine configuration before invoking train()."""
        request.require_authorization()
        engine = self.get(request.model_family)
        engine.validate(request)
        result = engine.train(request)
        if result.experiment_id != request.experiment_id:
            raise RuntimeError("El motor devolvió un experiment_id distinto al solicitado.")
        if result.model_family != request.model_family:
            raise RuntimeError("El motor devolvió una familia distinta a la solicitada.")
        return result
