"""Validated, serializable contracts for neural-field snapshots."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
import json, math
from typing import Any


def _finite_or_none(value: Any, name: str) -> float | None:
    if value is None: return None
    if isinstance(value, bool) or not isinstance(value, (int, float)): raise TypeError(f"{name} must be a finite number or None")
    result = float(value)
    if not math.isfinite(result): raise ValueError(f"{name} must be finite")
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
            if not getattr(self, name): raise ValueError(f"{name} cannot be empty")
        if self.training_step is not None and self.training_step < 0: raise ValueError("training_step cannot be negative")
        for key, value in self.metrics.items(): _finite_or_none(value, f"metrics.{key}")
        node_ids = {node.get("id") for node in self.nodes}
        if None in node_ids or len(node_ids) != len(self.nodes): raise ValueError("node ids must be present and unique")
        for node in self.nodes:
            coords = node.get("coordinates")
            if not isinstance(coords, (list, tuple)) or len(coords) != 4: raise ValueError("each node needs four visualization coordinates")
            for coordinate in coords: _finite_or_none(coordinate, "coordinates")
            _finite_or_none(node.get("activation"), "activation")
        for edge in self.edges:
            if edge.get("source") not in node_ids or edge.get("target") not in node_ids: raise ValueError("edge references an unknown node")
            _finite_or_none(edge.get("weight"), "edge.weight")

    def to_dict(self) -> dict[str, Any]: return asdict(self)
    def to_json(self) -> str: return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, sort_keys=True)
