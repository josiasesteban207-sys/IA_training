"""In-memory compatibility coordinator with rollback-safe device reservations."""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any


@dataclass
class TrainingAssignment:
    training_id: str
    model_id: str
    device_id: str
    estado: str = "asignado"


class TrainingCoordinator:
    """Coordinates reservations only; durable workflows live in core.runtime."""

    def __init__(self, device_manager: Any):
        self.device_manager = device_manager
        self.assignments: dict[str, TrainingAssignment] = {}
        self.active_models: dict[str, str] = {}
        self._lock = threading.RLock()

    def asignar(self, training_id: str, model_id: str, device_id: str) -> TrainingAssignment:
        if not all(isinstance(value, str) and value.strip() for value in (training_id, model_id, device_id)):
            raise ValueError("training_id, model_id y device_id deben ser textos no vacíos.")
        with self._lock:
            if training_id in self.assignments:
                raise ValueError("El identificador de entrenamiento ya existe.")
            if model_id in self.active_models:
                raise RuntimeError("El modelo ya está siendo entrenado por otro dispositivo.")
            device = self.device_manager.obtener(device_id)
            if device is None:
                raise ValueError("Dispositivo no encontrado.")
            if not device.autorizado:
                raise PermissionError("El dispositivo no está autorizado para entrenar.")
            if any(
                item.device_id == device_id and item.estado == "ejecutando"
                for item in self.assignments.values()
            ):
                raise RuntimeError("El dispositivo ya está ejecutando otro entrenamiento.")

            # Reserve the device first. If this fails, coordinator state remains untouched.
            self.device_manager.iniciar_entrenamiento(device_id)
            assignment = TrainingAssignment(
                training_id=training_id,
                model_id=model_id,
                device_id=device_id,
                estado="ejecutando",
            )
            self.assignments[training_id] = assignment
            self.active_models[model_id] = training_id
            return assignment

    def _get_active(self, training_id: str) -> TrainingAssignment:
        assignment = self.assignments.get(training_id)
        if assignment is None:
            raise ValueError("Entrenamiento no encontrado.")
        if assignment.estado != "ejecutando":
            raise RuntimeError("El entrenamiento no está activo.")
        return assignment

    def finalizar(self, training_id: str) -> TrainingAssignment:
        with self._lock:
            assignment = self._get_active(training_id)
            self.device_manager.finalizar_entrenamiento(assignment.device_id)
            assignment.estado = "completado"
            self.active_models.pop(assignment.model_id, None)
            return assignment

    def cancelar(self, training_id: str) -> TrainingAssignment:
        with self._lock:
            assignment = self.assignments.get(training_id)
            if assignment is None:
                raise ValueError("Entrenamiento no encontrado.")
            if assignment.estado == "ejecutando":
                self.device_manager.finalizar_entrenamiento(assignment.device_id)
                self.active_models.pop(assignment.model_id, None)
            elif assignment.estado != "cancelado":
                raise RuntimeError("Solo se puede cancelar una asignación activa.")
            assignment.estado = "cancelado"
            return assignment

    def obtener(self, training_id: str) -> TrainingAssignment | None:
        with self._lock:
            return self.assignments.get(training_id)

    def obtener_activos(self) -> list[TrainingAssignment]:
        with self._lock:
            return [item for item in self.assignments.values() if item.estado == "ejecutando"]

    def modelo_entrenando(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self.active_models
