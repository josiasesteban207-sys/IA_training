"""Persistent, atomic model catalog for AI_TRAINER."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any


@dataclass
class ModelRecord:
    id: int
    nombre: str
    framework: str
    arquitectura: str
    dataset: str
    version: str
    metricas: dict[str, float] = field(default_factory=dict)
    estado: str = "registrado"
    ruta_modelo: str | None = None
    creado: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ModelRegistry:
    """JSON-backed registry with atomic replacement and fail-closed loading."""

    SCHEMA_VERSION = 1

    def __init__(self, directorio: str | Path = "models"):
        self.directorio = Path(directorio)
        self.directorio.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.directorio / "registry.json"
        self.modelos: dict[int, ModelRecord] = {}
        self.contador = 0
        self._lock = threading.RLock()
        self._load()

    @staticmethod
    def _validate_text(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} debe ser un texto no vacío.")
        return value.strip()

    @staticmethod
    def _normalize_metrics(metrics: dict[str, Any] | None) -> dict[str, float]:
        if metrics is None:
            return {}
        if not isinstance(metrics, dict):
            raise ValueError("metricas debe ser un diccionario.")
        normalized: dict[str, float] = {}
        for key, value in metrics.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Las claves de metricas deben ser textos no vacíos.")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"La métrica {key!r} debe ser numérica.")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"La métrica {key!r} debe ser finita.")
            normalized[key] = number
        return normalized

    def _load(self) -> None:
        if not self.registry_path.exists():
            return
        try:
            payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("El catálogo persistido debe ser un objeto JSON.")
            if payload.get("schema_version") != self.SCHEMA_VERSION:
                raise ValueError("Versión de esquema de ModelRegistry no compatible.")
            records = payload.get("models")
            if not isinstance(records, list):
                raise ValueError("El catálogo persistido no contiene una lista de modelos.")
            loaded: dict[int, ModelRecord] = {}
            for item in records:
                record = ModelRecord(**item)
                if not isinstance(record.id, int) or record.id <= 0 or record.id in loaded:
                    raise ValueError("El catálogo contiene identificadores inválidos o duplicados.")
                record.metricas = self._normalize_metrics(record.metricas)
                loaded[record.id] = record
            self.modelos = loaded
            self.contador = max(loaded, default=0)
        except (OSError, json.JSONDecodeError, TypeError, KeyError, AttributeError) as error:
            raise ValueError(f"No se pudo cargar el catálogo de modelos: {error}") from error

    def _persist(self) -> None:
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "models": [asdict(self.modelos[key]) for key in sorted(self.modelos)],
        }
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.directorio,
                prefix=".registry-",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_path = stream.name
                json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, self.registry_path)
        except OSError:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)
            raise

    def registrar(
        self,
        nombre: str,
        framework: str,
        arquitectura: str,
        dataset: str,
        version: str,
        metricas: dict[str, float] | None,
        ruta_modelo: str | None = None,
    ) -> ModelRecord:
        with self._lock:
            next_id = self.contador + 1
            record = ModelRecord(
                id=next_id,
                nombre=self._validate_text(nombre, "nombre"),
                framework=self._validate_text(framework, "framework"),
                arquitectura=self._validate_text(arquitectura, "arquitectura"),
                dataset=self._validate_text(dataset, "dataset"),
                version=self._validate_text(version, "version"),
                metricas=self._normalize_metrics(metricas),
                ruta_modelo=str(ruta_modelo) if ruta_modelo is not None else None,
            )
            self.modelos[record.id] = record
            previous_counter = self.contador
            self.contador = next_id
            try:
                self._persist()
            except OSError:
                self.modelos.pop(record.id, None)
                self.contador = previous_counter
                raise
            return record

    def obtener(self, modelo_id: int) -> ModelRecord | None:
        with self._lock:
            return self.modelos.get(modelo_id)

    def listar(self) -> list[ModelRecord]:
        with self._lock:
            return [self.modelos[key] for key in sorted(self.modelos)]

    def cambiar_estado(self, modelo_id: int, estado: str) -> ModelRecord:
        with self._lock:
            model = self.obtener(modelo_id)
            if model is None:
                raise ValueError("Modelo no encontrado.")
            normalized = self._validate_text(estado, "estado")
            previous = model.estado
            model.estado = normalized
            try:
                self._persist()
            except OSError:
                model.estado = previous
                raise
            return model
