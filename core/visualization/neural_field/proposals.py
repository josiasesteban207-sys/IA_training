"""Evidence-labeled visualization snapshots for proposed MLP architectures."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json

from core.planning.architecture_recommender import ArchitectureRecommendation
from core.visualization.neural_field.schema import NeuralFieldSnapshot


def build_mlp_proposal_snapshot(
    input_units: int,
    recommendation: ArchitectureRecommendation,
    *,
    max_nodes_per_layer: int = 64,
    max_edges: int = 5_000,
) -> NeuralFieldSnapshot:
    """Build a topology-only snapshot; weights and activations remain absent."""
    for name, value in (
        ("input_units", input_units),
        ("max_nodes_per_layer", max_nodes_per_layer),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} debe ser un entero positivo.")
    if isinstance(max_edges, bool) or not isinstance(max_edges, int) or max_edges < 0:
        raise ValueError("max_edges debe ser un entero no negativo.")
    if not isinstance(recommendation, ArchitectureRecommendation):
        raise TypeError("recommendation debe ser ArchitectureRecommendation.")

    widths = [input_units, *recommendation.hidden_layers, recommendation.output_units]
    layer_names = ["input", *("hidden" for _ in recommendation.hidden_layers), "output"]
    nodes = []
    layers = []
    node_ids: list[list[str]] = []
    nodes_truncated = False

    for layer_index, (kind, width) in enumerate(zip(layer_names, widths)):
        displayed = min(width, max_nodes_per_layer)
        nodes_truncated = nodes_truncated or displayed < width
        ids = []
        for unit_index in range(displayed):
            node_id = f"proposal-layer-{layer_index}-unit-{unit_index}"
            ids.append(node_id)
            vertical = (
                (unit_index - (displayed - 1) / 2) / max(displayed, 1)
            ) * 4.0
            nodes.append({
                "id": node_id,
                "layer_index": layer_index,
                "unit_index": unit_index,
                "node_type": kind,
                "planned": True,
                "coordinates": [float(layer_index * 2), vertical, 0.0, 0.0],
                "activation": None,
                "activation_status": "not_captured",
            })
        node_ids.append(ids)
        layers.append({
            "index": layer_index,
            "type": kind,
            "units": width,
            "displayed_units": displayed,
            "truncated": displayed < width,
        })

    edges = []
    total_possible_edges = sum(
        len(node_ids[index]) * len(node_ids[index + 1])
        for index in range(len(node_ids) - 1)
    )
    for layer_index in range(len(node_ids) - 1):
        for source in node_ids[layer_index]:
            for target in node_ids[layer_index + 1]:
                if len(edges) >= max_edges:
                    break
                edges.append({
                    "source": source,
                    "target": target,
                    "weight": None,
                    "weight_status": "not_trained",
                    "planned": True,
                })
            if len(edges) >= max_edges:
                break
        if len(edges) >= max_edges:
            break

    architecture = "MLP " + " → ".join(str(width) for width in widths)
    identity = json.dumps(
        {
            "architecture": architecture,
            "family": recommendation.family,
            "parameters": recommendation.estimated_parameters,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    snapshot_id = "proposal-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return NeuralFieldSnapshot(
        snapshot_id=snapshot_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        model_type="architecture_proposal",
        architecture=architecture,
        layers=layers,
        nodes=nodes,
        edges=edges,
        training_step=None,
        metrics={},
        provenance={
            "origin": "architecture_recommender",
            "visualization_only": True,
            "weights": "not_trained",
            "edge_weight_source": "not_trained",
            "activations": "not_captured",
            "activation_source": "not_captured",
            "nodes_truncated": nodes_truncated,
            "edges_truncated": total_possible_edges > len(edges),
            "node_limit_per_layer": max_nodes_per_layer,
            "edge_limit": max_edges,
        },
    )
