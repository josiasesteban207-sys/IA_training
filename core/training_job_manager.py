"""Thread-safe legacy training job state machine with defensive snapshots."""
from __future__ import annotations

from copy import deepcopy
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
    """Manage in-memory job metadata; never launches or retries training."""

    def __init__(self):
        self._jobs: dict[int, TrainingJob] = {}
        self._contador = 0
        self._lock = threading.RLock()

    @property
    def jobs(self) -> dict[int, TrainingJob]:
        with self._lock:
            return deepcopy(self._jobs)

    @property
    def contador(self) -> int:
        with self._lock:
            return self._contador

    @staticmethod
    def _text(value: Any, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} debe ser un texto no vacío.")
        return value.strip()

    @staticmethod
    def _job_id(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("job_id debe ser un entero positivo.")
        return value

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
            normalized_key = key.strip()
            if normalized_key in result:
                raise ValueError(f"Nombre de métrica duplicado: {normalized_key!r}.")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"La métrica {key!r} debe ser numérica.")
            try:
                number = float(value)
            except OverflowError as error:
                raise ValueError(f"La métrica {key!r} debe ser finita.") from error
            if not math.isfinite(number):
                raise ValueError(f"La métrica {key!r} debe ser finita.")
            result[normalized_key] = number
        return result

    def _get(self, job_id: int) -> TrainingJob:
        key = self._job_id(job_id)
        job = self._jobs.get(key)
        if job is None:
            raise ValueError("Job no encontrado.")
        return job

    def crear_job(self, tipo, modelo, framework, dataset, configuracion) -> TrainingJob:
        if not isinstance(configuracion, dict):
            raise ValueError("configuracion debe ser un diccionario.")
        try:
            config = deepcopy(configuracion)
        except Exception as error:
            raise ValueError(
                "configuracion debe contener valores que puedan copiarse de forma segura."
            ) from error
        epochs = config.get("epochs", 1)
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("configuracion['epochs'] debe ser un entero positivo.")

        fields = {
            "tipo": self._text(tipo, "tipo"),
            "modelo": self._text(modelo, "modelo"),
            "framework": self._text(framework, "framework"),
            "dataset": self._text(dataset, "dataset"),
        }
        with self._lock:
            job = TrainingJob(
                id=self._contador + 1,
                tipo=fields["tipo"],
                modelo=fields["modelo"],
                framework=fields["framework"],
                dataset=fields["dataset"],
                configuracion=config,
                epoch_total=epochs,
            )
            self._jobs[job.id] = job
            self._contador = job.id
            return deepcopy(job)

    def iniciar(self, job_id: int) -> TrainingJob:
        with self._lock:
            job = self._get(job_id)
            if job.estado not in (JobStatus.PENDIENTE, JobStatus.PAUSADO):
                raise ValueError("El job no puede iniciarse en su estado actual.")
            job.estado = JobStatus.EJECUTANDO
            return deepcopy(job)

    def actualizar_progreso(self, job_id: int, epoch: int, metricas=None) -> TrainingJob:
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
            return deepcopy(job)

    def completar(self, job_id: int) -> TrainingJob:
        with self._lock:
            job = self._get(job_id)
            if job.estado is not JobStatus.EJECUTANDO:
                raise RuntimeError("Solo se puede completar un job en ejecución.")
            if job.epoch_actual < job.epoch_total:
                raise RuntimeError("No se puede completar un job antes de alcanzar epoch_total.")
            job.estado = JobStatus.COMPLETADO
            job.progreso = 100.0
            return deepcopy(job)

    def pausar(self, job_id: int) -> TrainingJob:
        with self._lock:
            job = self._get(job_id)
            if job.estado is not JobStatus.EJECUTANDO:
                raise ValueError("El job no está ejecutándose.")
            job.estado = JobStatus.PAUSADO
            return deepcopy(job)

    def cancelar(self, job_id: int) -> TrainingJob:
        with self._lock:
            job = self._get(job_id)
            if job.estado not in (JobStatus.PENDIENTE, JobStatus.EJECUTANDO, JobStatus.PAUSADO):
                raise RuntimeError("Solo se puede cancelar un job pendiente o activo.")
            job.estado = JobStatus.CANCELADO
            return deepcopy(job)

    def registrar_error(self, job_id: int, error: Any) -> TrainingJob:
        if error is None:
            raise ValueError("El error no puede estar vacío.")
        message = str(error).strip()
        if not message:
            raise ValueError("El error no puede estar vacío.")
        with self._lock:
            job = self._get(job_id)
            if job.estado not in (JobStatus.EJECUTANDO, JobStatus.PAUSADO):
                raise RuntimeError("Solo se puede registrar un error en un job activo.")
            job.estado = JobStatus.ERROR
            job.error = message
            return deepcopy(job)

    def obtener(self, job_id: int) -> TrainingJob:
        with self._lock:
            return deepcopy(self._get(job_id))

    def listar(self) -> list[TrainingJob]:
        with self._lock:
            return [deepcopy(self._jobs[key]) for key in sorted(self._jobs)]
