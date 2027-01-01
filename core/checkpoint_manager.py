"""Validated, per-job checkpoint metadata with atomic manifest persistence."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any


@dataclass
class Checkpoint:
    epoch: int
    ruta: str
    metricas: dict[str, float]
    es_mejor: bool = False


class CheckpointManager:
    SCHEMA_VERSION = 1

    def __init__(self, directorio: str | Path = "models/checkpoints"):
        self.directorio = Path(directorio)
        self.directorio.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.directorio / "checkpoints.json"
        self._checkpoints: dict[str, list[Checkpoint]] = {}
        self._best_by_job: dict[str, Checkpoint] = {}
        self._last_selected: Checkpoint | None = None
        self._lock = threading.RLock()
        self._load()

    @property
    def checkpoints(self) -> dict[str, list[Checkpoint]]:
        with self._lock:
            return deepcopy(self._checkpoints)

    @property
    def mejor_checkpoint(self) -> Checkpoint | None:
        with self._lock:
            return deepcopy(self._last_selected)

    @staticmethod
    def _job_key(job_id: Any) -> str:
        if isinstance(job_id, bool) or not isinstance(job_id, (str, int)):
            raise ValueError("job_id debe ser texto o entero.")
        key = str(job_id).strip()
        if not key:
            raise ValueError("job_id no puede estar vacío.")
        return key

    @staticmethod
    def _validate_checkpoint(epoch: Any, metricas: Any, ruta: Any) -> tuple[int, dict[str, float], str]:
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch debe ser un entero no negativo.")
        if not isinstance(ruta, (str, Path)) or not str(ruta).strip():
            raise ValueError("ruta debe ser una ruta no vacía.")
        if not isinstance(metricas, dict):
            raise ValueError("metricas debe ser un diccionario.")

        normalized: dict[str, float] = {}
        for name, value in metricas.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Los nombres de métricas deben ser textos no vacíos.")
            normalized_name = name.strip()
            if normalized_name in normalized:
                raise ValueError(f"Nombre de métrica duplicado: {normalized_name!r}.")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"La métrica {name!r} debe ser numérica.")
            try:
                number = float(value)
            except OverflowError as error:
                raise ValueError(f"La métrica {name!r} debe ser finita.") from error
            if not math.isfinite(number):
                raise ValueError(f"La métrica {name!r} debe ser finita.")
            normalized[normalized_name] = number
        return epoch, normalized, str(ruta).strip()

    def _load(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("El manifiesto debe ser un objeto JSON.")
            version = payload.get("schema_version")
            if isinstance(version, bool) or not isinstance(version, int) or version != self.SCHEMA_VERSION:
                raise ValueError("Versión de manifiesto de checkpoints no compatible.")
            if set(payload) != {"schema_version", "jobs"}:
                raise ValueError("El manifiesto contiene campos inesperados.")
            jobs = payload["jobs"]
            if not isinstance(jobs, dict):
                raise ValueError("El manifiesto no contiene un mapa de trabajos.")

            loaded: dict[str, list[Checkpoint]] = {}
            best: dict[str, Checkpoint] = {}
            for job_id, entries in jobs.items():
                if not isinstance(job_id, str) or not job_id or job_id != job_id.strip() or not isinstance(entries, list):
                    raise ValueError("Entrada de trabajo inválida en el manifiesto.")
                checkpoints: list[Checkpoint] = []
                epochs: set[int] = set()
                for entry in entries:
                    if not isinstance(entry, dict) or set(entry) != {"epoch", "ruta", "metricas", "es_mejor"}:
                        raise ValueError("Entrada de checkpoint inválida.")
                    epoch, metrics, path = self._validate_checkpoint(
                        entry["epoch"], entry["metricas"], entry["ruta"]
                    )
                    if epoch in epochs:
                        raise ValueError("El manifiesto contiene epochs duplicados.")
                    epochs.add(epoch)
                    if not isinstance(entry["es_mejor"], bool):
                        raise ValueError("La marca es_mejor debe ser booleana.")
                    checkpoint = Checkpoint(epoch, path, metrics, entry["es_mejor"])
                    checkpoints.append(checkpoint)
                    if checkpoint.es_mejor:
                        if job_id in best:
                            raise ValueError("Un trabajo no puede tener más de un mejor checkpoint.")
                        best[job_id] = checkpoint
                loaded[job_id] = checkpoints

            self._checkpoints = loaded
            self._best_by_job = best
        except (OSError, UnicodeError, TypeError, KeyError, ValueError) as error:
            raise ValueError(f"No se pudo cargar el manifiesto de checkpoints: {error}") from error

    def _persist(self) -> None:
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "jobs": {
                job_id: [asdict(item) for item in entries]
                for job_id, entries in sorted(self._checkpoints.items())
            },
        }
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.directorio,
                prefix=".checkpoints-", suffix=".tmp", delete=False,
            ) as stream:
                temporary_path = stream.name
                json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, self.manifest_path)
            temporary_path = None
        finally:
            if temporary_path and os.path.exists(temporary_path):
                try:
                    os.unlink(temporary_path)
                except OSError:
                    pass

    def registrar(self, job_id: str | int, epoch: int, metricas: dict[str, float], ruta: str | Path) -> Checkpoint:
        key = self._job_key(job_id)
        epoch, normalized_metrics, path = self._validate_checkpoint(epoch, metricas, ruta)
        with self._lock:
            entries = self._checkpoints.setdefault(key, [])
            if any(item.epoch == epoch for item in entries):
                raise ValueError("Ya existe un checkpoint para ese trabajo y epoch.")
            checkpoint = Checkpoint(epoch, path, normalized_metrics)
            entries.append(checkpoint)
            try:
                self._persist()
            except BaseException:
                entries.remove(checkpoint)
                if not entries:
                    self._checkpoints.pop(key, None)
                raise
            return deepcopy(checkpoint)

    def establecer_mejor(self, job_id: str | int, epoch: int) -> Checkpoint | None:
        key = self._job_key(job_id)
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch debe ser un entero no negativo.")
        with self._lock:
            entries = self._checkpoints.get(key, [])
            selected = next((item for item in entries if item.epoch == epoch), None)
            if selected is None:
                return None
            previous_flags = [item.es_mejor for item in entries]
            previous_best = self._best_by_job.get(key)
            previous_last = self._last_selected
            for item in entries:
                item.es_mejor = item is selected
            self._best_by_job[key] = selected
            self._last_selected = selected
            try:
                self._persist()
            except BaseException:
                for item, flag in zip(entries, previous_flags):
                    item.es_mejor = flag
                if previous_best is None:
                    self._best_by_job.pop(key, None)
                else:
                    self._best_by_job[key] = previous_best
                self._last_selected = previous_last
                raise
            return deepcopy(selected)

    def obtener(self, job_id: str | int) -> list[Checkpoint]:
        key = self._job_key(job_id)
        with self._lock:
            return deepcopy(self._checkpoints.get(key, []))

    def obtener_mejor(self, job_id: str | int) -> Checkpoint | None:
        key = self._job_key(job_id)
        with self._lock:
            selected = self._best_by_job.get(key)
            self._last_selected = selected
            return deepcopy(selected)
