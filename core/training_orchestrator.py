"""Orquestación explícita de los modos de entrenamiento disponibles."""
from dataclasses import dataclass
from typing import Any


@dataclass
class TrainingRequest:
    modo: str
    parametros: dict[str, Any]


class TrainingOrchestrator:
    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline

    def entrenar(self, request: TrainingRequest) -> dict[str, Any]:
        modo = request.modo.strip().lower()
        if modo == "ml":
            return self.pipeline.ejecutar_ml(**request.parametros)
        if modo == "dl":
            return self.pipeline.ejecutar_dl(**request.parametros)
        if modo in {"hybrid", "hibrido", "híbrido"}:
            raise NotImplementedError(
                "El modo híbrido permanece experimental y no está disponible "
                "en el orquestador de producción. Ejecuta ML y DL por separado."
            )
        raise ValueError(f"Modo '{modo}' no soportado.")

    @staticmethod
    def modos_disponibles() -> list[str]:
        return ["ml", "dl"]
