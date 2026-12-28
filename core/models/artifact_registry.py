"""Append-only artifact catalog with approval-gated promotion."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from uuid import uuid4


class ArtifactRegistry:
    """Catalog artifacts by content hash; promotion never deletes prior history."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self.catalog_path = self.root / "artifacts.jsonl"
        self.promotions_path = self.root / "promotions.jsonl"
        self.current_path = self.root / "current.json"

    @staticmethod
    def _digest(path: Path) -> str:
        digest = sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    def register(self, artifact_path: str | Path, *, experiment_id: str, model_family: str, metrics: dict[str, float] | None = None) -> dict[str, Any]:
        path = Path(artifact_path).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError("El artefacto debe ser un archivo regular.")
        if not experiment_id.strip() or model_family not in {"ml", "dl", "llm"}:
            raise ValueError("experiment_id o model_family no válidos.")
        clean_metrics = metrics or {}
        for key, value in clean_metrics.items():
            if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("Las métricas deben ser valores numéricos con claves de texto.")
        record = {
            "schema_version": 1,
            "artifact_id": uuid4().hex,
            "experiment_id": experiment_id,
            "model_family": model_family,
            "artifact_path": str(path),
            "sha256": self._digest(path),
            "size_bytes": path.stat().st_size,
            "metrics": clean_metrics,
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        self._append(self.catalog_path, record)
        return record

    @staticmethod
    def _append(path: Path, record: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with path.open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def records(self) -> list[dict[str, Any]]:
        if not self.catalog_path.is_file():
            return []
        result = []
        with self.catalog_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    if item.get("schema_version") == 1 and isinstance(item.get("artifact_id"), str):
                        result.append(item)
                except (json.JSONDecodeError, AttributeError):
                    continue
        return result

    def promote(self, artifact_id: str, *, approved: bool = False) -> dict[str, Any]:
        if approved is not True:
            raise PermissionError("Promoción bloqueada: se requiere aprobación humana explícita.")
        matches = [item for item in self.records() if item["artifact_id"] == artifact_id]
        if len(matches) != 1:
            raise LookupError("No se encontró un artefacto único con ese identificador.")
        record = matches[0]
        path = Path(record["artifact_path"])
        if not path.is_file() or self._digest(path) != record["sha256"]:
            raise ValueError("El artefacto cambió o ya no está disponible; promoción cancelada.")
        promotion = {
            "schema_version": 1,
            "artifact_id": artifact_id,
            "experiment_id": record["experiment_id"],
            "model_family": record["model_family"],
            "sha256": record["sha256"],
            "promoted_at": datetime.now(timezone.utc).isoformat(),
            "approval": "explicit_user_approval",
        }
        self._append(self.promotions_path, promotion)
        fd, temp_name = tempfile.mkstemp(prefix="current.", suffix=".tmp", dir=self.root)
        temporary = Path(temp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(promotion, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.current_path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return promotion
