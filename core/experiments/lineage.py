"""Append-only parent/child lineage for experiment reproducibility."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


class ExperimentLineageStore:
    """Track experiment ancestry without storing dataset contents or secrets."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()

    def records(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        result = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    if item.get("schema_version") == 1 and isinstance(item.get("parent_id"), str) and isinstance(item.get("child_id"), str):
                        result.append(item)
                except (json.JSONDecodeError, AttributeError):
                    continue
        return result

    def add(self, parent_id: str, child_id: str, *, relation: str = "derived_from") -> dict[str, Any]:
        parent_id, child_id = parent_id.strip(), child_id.strip()
        if not parent_id or not child_id or parent_id == child_id:
            raise ValueError("Los identificadores deben ser distintos y no estar vacíos.")
        if not relation.strip():
            raise ValueError("relation no puede estar vacía.")
        records = self.records()
        if any(item["parent_id"] == parent_id and item["child_id"] == child_id for item in records):
            raise ValueError("La relación de linaje ya existe.")
        # Adding parent -> child would create a cycle if child already reaches parent.
        children: dict[str, set[str]] = {}
        for item in records:
            children.setdefault(item["parent_id"], set()).add(item["child_id"])
        pending, visited = [child_id], set()
        while pending:
            node = pending.pop()
            if node == parent_id:
                raise ValueError("La relación crearía un ciclo en el linaje.")
            if node not in visited:
                visited.add(node)
                pending.extend(children.get(node, ()))
        record = {
            "schema_version": 1,
            "parent_id": parent_id,
            "child_id": child_id,
            "relation": relation,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
        return record

    def ancestors(self, experiment_id: str) -> tuple[str, ...]:
        parents: dict[str, set[str]] = {}
        for item in self.records():
            parents.setdefault(item["child_id"], set()).add(item["parent_id"])
        found, pending = set(), list(parents.get(experiment_id, ()))
        while pending:
            node = pending.pop()
            if node not in found:
                found.add(node)
                pending.extend(parents.get(node, ()))
        return tuple(sorted(found))
