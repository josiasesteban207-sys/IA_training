"""Thread-safe legacy training job state machine.

This compatibility manager is intentionally in-memory. Durable supervised
workflow execution is implemented separately by the runtime execution ledger.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import math
import threading
from typing import Any


class JobStatus(Enum):
    PENDIENTE = "pendiente"
    EJECUTANDO = "ejecutando"
    PAUSADO = "pausado"
    COMPLETADO = "completado"
    ERROR = "error"
    CANCELADO = "cancelado"


@dataclass
class TrainingJob:
    id: int
    tipo: str
    modelo: str
    framework: str
    dataset: str
    configuracion: dict[str, Any]
    estado: JobStatus = JobStatus.PENDIENTE
    progreso: float = 0.0
    epoch_actual: int = 0
    epoch_total: int = 0
    metricas: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    creado: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class TrainingJobManager:
    """Manage legacy job metadata without launching or retrying training."""

    def __init__(self):
        self.jobs: dict[int, TrainingJob] = {}
        self.contador = 0
        self._lock = threading.RLock()

    @staticmethod
    def _text(value: Any, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} debe ser un texto no vacío.")
        return value.strip()

    @staticmethod
    def _metrics(values: dict[str, Any] | None) -> dict[str, float]:
        if values is None:
            return {}
        if not isinstance(values, dict):
            raise ValueError("metricas debe ser un diccionario.")
        result: dict[str, float] = {}
        for key, value in values.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Cada nombre de métrica debe ser texto no vacío.")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"La métrica {key!r} debe ser numérica.")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"La métrica {key!r} debe ser finita.")
            result[key.strip()] = number
        return result

    def crear_job(self, tipo, modelo, framework, dataset, configuracion):
        if not isinstance(configuracion, dict):
            raise ValueError("configuracion debe ser un diccionario.")
        config = dict(configuracion)
        epochs = config.get("epochs", 1)
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("configuracion['epochs'] debe ser un entero positivo.")
        with self._lock:
            job = TrainingJob(
                id=self.contador + 1,
                tipo=self._text(tipo, "tipo"),
                modelo=self._text(modelo, "modelo"),
                framework=self._text(framework, "framework"),
                dataset=self._text(dataset, "dataset"),
                configuracion=config,
                epoch_total=epochs,
            )
            self.jobs[job.id] = job
            self.contador = job.id
            return job

    def _get(self, job_id: int) -> TrainingJob:
        job = self.jobs.get(job_id)
        if job is None:
            raise ValueError("Job no encontrado.")
        return job

    def iniciar(self, job_id):
        with self._lock:
            job = self._get(job_id)
            if job.estado not in (JobStatus.PENDIENTE, JobStatus.PAUSADO):
                raise ValueError("El job no puede iniciarse en su estado actual.")
            job.estado = JobStatus.EJECUTANDO
            return job

    def actualizar_progreso(self, job_id, epoch, metricas=None):
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch debe ser un entero no negativo.")
        normalized = self._metrics(metricas)
        with self._lock:
            job = self._get(job_id)
            if job.estado is not JobStatus.EJECUTANDO:
                raise RuntimeError("Solo se actualiza el progreso de un job en ejecución.")
            if epoch < job.epoch_actual or epoch > job.epoch_total:
                raise ValueError("epoch debe ser monotónico y no superar epoch_total.")
            job.epoch_actual = epoch
            job.progreso = epoch / job.epoch_total * 100.0
            job.metricas.update(normalized)
            return job

    def completar(self, job_id):
        with self._lock:
            job = self._get(job_id)
            if job.estado is not JobStatus.EJECUTANDO:
                raise RuntimeError("Solo se puede completar un job en ejecución.")
            if job.epoch_actual < job.epoch_total:
                raise RuntimeError("No se puede completar un job antes de alcanzar epoch_total.")
            job.estado = JobStatus.COMPLETADO
            job.progreso = 100.0
            return job

    def pausar(self, job_id):
        with self._lock:
            job = self._get(job_id)
            if job.estado is not JobStatus.EJECUTANDO:
                raise ValueError("El job no está ejecutándose.")
            job.estado = JobStatus.PAUSADO
            return job

    def cancelar(self, job_id):
        with self._lock:
            job = self._get(job_id)
            if job.estado not in (JobStatus.PENDIENTE, JobStatus.EJECUTANDO, JobStatus.PAUSADO):
                raise RuntimeError("Solo se puede cancelar un job pendiente o activo.")
            job.estado = JobStatus.CANCELADO
            return job

    def registrar_error(self, job_id, error):
        message = str(error).strip()
        if not message:
            raise ValueError("El error no puede estar vacío.")
        with self._lock:
            job = self._get(job_id)
            if job.estado not in (JobStatus.EJECUTANDO, JobStatus.PAUSADO):
                raise RuntimeError("Solo se puede registrar un error en un job activo.")
            job.estado = JobStatus.ERROR
            job.error = message
            return job

    def obtener(self, job_id):
        with self._lock:
            return self.jobs.get(job_id)

    def listar(self):
        with self._lock:
            return [self.jobs[key] for key in sorted(self.jobs)]
