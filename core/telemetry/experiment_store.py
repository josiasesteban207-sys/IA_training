"""Append-only JSONL store for experiment resource summaries."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any


class ExperimentTelemetryStore:
    """Persist resource summaries without dataset contents or dataset paths."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()

    def append(self, experiment_id: str, model_family: str, summary: dict[str, Any]) -> None:
        if not experiment_id.strip() or not model_family.strip():
            raise ValueError("experiment_id y model_family son obligatorios.")
        payload = {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "model_family": model_family,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "resources": summary,
        }
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        records = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    if item.get("schema_version") == 1 and isinstance(item.get("resources"), dict):
                        records.append(item)
                except (json.JSONDecodeError, AttributeError):
                    continue
        return records
