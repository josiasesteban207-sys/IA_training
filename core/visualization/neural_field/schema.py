"""Validated, serializable contracts for neural-field snapshots."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any


def _finite_or_none(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number or None")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class NeuralFieldSnapshot:
    snapshot_id: str
    created_at: str
    model_type: str
    architecture: str
    layers: list[dict[str, Any]] = field(default_factory=list)
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    training_step: int | None = None
    metrics: dict[str, float | None] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self) -> None:
        for name in ("snapshot_id", "created_at", "model_type", "architecture"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.training_step is not None:
            if isinstance(self.training_step, bool) or not isinstance(self.training_step, int):
                raise TypeError("training_step must be an integer or None")
            if self.training_step < 0:
                raise ValueError("training_step cannot be negative")
        if isinstance(self.schema_version, bool) or self.schema_version != 1:
            raise ValueError("unsupported neural-field schema_version")
        if not isinstance(self.metrics, dict):
            raise TypeError("metrics must be a dictionary")
        for key, value in self.metrics.items():
            _finite_or_none(value, f"metrics.{key}")

        node_ids: set[str] = set()
        for node in self.nodes:
            if not isinstance(node, dict):
                raise TypeError("each node must be a dictionary")
            node_id = node.get("id")
            if not isinstance(node_id, str) or not node_id:
                raise ValueError("node ids must be non-empty strings")
            if node_id in node_ids:
                raise ValueError("node ids must be unique")
            node_ids.add(node_id)
            coords = node.get("coordinates")
            if not isinstance(coords, (list, tuple)) or len(coords) != 4:
                raise ValueError("each node needs four visualization coordinates")
            for coordinate in coords:
                if coordinate is None:
                    raise ValueError("visualization coordinates cannot be missing")
                _finite_or_none(coordinate, "coordinates")
            _finite_or_none(node.get("activation"), "activation")

        for edge in self.edges:
            if not isinstance(edge, dict):
                raise TypeError("each edge must be a dictionary")
            if edge.get("source") not in node_ids or edge.get("target") not in node_ids:
                raise ValueError("edge references an unknown node")
            _finite_or_none(edge.get("weight"), "edge.weight")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )
