"""Registro persistente de experimentos en formato JSON Lines."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import uuid
from typing import Any


def _json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Tipo no serializable: {type(value).__name__}")


class ExperimentTracker:
    def __init__(self, path: str | Path = "runs/experiments.jsonl") -> None:
        self.path = Path(path).expanduser()
        self._lock = threading.Lock()

    def registrar(
        self,
        *,
        tarea: str,
        modelo: str,
        dataset: str,
        metricas: dict[str, Any] | None = None,
        parametros: dict[str, Any] | None = None,
        artefactos: dict[str, str | Path] | None = None,
        estado: str = "completado",
        notas: str = "",
    ) -> dict[str, Any]:
        if not tarea.strip() or not modelo.strip():
            raise ValueError("tarea y modelo son obligatorios.")
        if estado not in {"completado", "fallido", "cancelado", "experimental"}:
            raise ValueError("estado no válido.")

        record = {
            "id": uuid.uuid4().hex,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "tarea": tarea.strip(),
            "modelo": modelo.strip(),
            "dataset": str(dataset),
            "metricas": metricas or {},
            "parametros": parametros or {},
            "artefactos": artefactos or {},
            "estado": estado,
            "notas": notas,
        }
        # Serializar antes de abrir el archivo para no dejar líneas parciales.
        line = json.dumps(record, ensure_ascii=False, default=_json_default, allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(line + "\n")
                stream.flush()
        return record

    def listar(self, limit: int | None = None) -> list[dict[str, Any]]:
        if limit is not None and limit < 0:
            raise ValueError("limit no puede ser negativo.")
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Registro JSON inválido en línea {line_number} de {self.path}."
                    ) from error
        records.reverse()
        return records[:limit] if limit is not None else records

    def obtener(self, experiment_id: str) -> dict[str, Any] | None:
        for record in self.listar():
            if record.get("id") == experiment_id:
                return record
        return None

    def contar_por_estado(self) -> dict[str, int]:
        summary: dict[str, int] = {}
        for record in self.listar():
            state = str(record.get("estado", "desconocido"))
            summary[state] = summary.get(state, 0) + 1
        return summary
