"""Punto de control del modo híbrido experimental.

El modo híbrido no se habilita en producción hasta disponer de una
implementación validada sin fuga de datos y con evaluación común.
"""
from __future__ import annotations

from typing import Any


class HybridTrainingEngine:
    def __init__(
        self,
        ml_engine: Any,
        dl_engine: Any,
        evaluation_engine: Any,
        policy_engine: Any | None = None,
        model_registry: Any | None = None,
        checkpoint_manager: Any | None = None,
    ) -> None:
        self.ml_engine = ml_engine
        self.dl_engine = dl_engine
        self.evaluation_engine = evaluation_engine
        self.policy_engine = policy_engine
        self.model_registry = model_registry
        self.checkpoint_manager = checkpoint_manager

    def entrenar(self, parametros_ml: dict, parametros_dl: dict):
        raise NotImplementedError(
            "El modo híbrido está reservado para desarrollo. "
            "No se ejecuta hasta validar partición común, ausencia de fuga "
            "de datos, métricas comparables y recuperación de checkpoints."
        )
