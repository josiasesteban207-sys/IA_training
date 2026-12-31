"""Evidence-backed adapters for PyTorch modules and fitted sklearn MLPs."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
from typing import Any

from .schema import NeuralFieldSnapshot


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, RuntimeError):
        return None
    return result if math.isfinite(result) else None


def _node_id(layer: int, index: int) -> str:
    return f"layer-{layer}-unit-{index}"


def _output_width(module: Any, torch: Any) -> int | None:
    """Return a known output-feature width without guessing from arbitrary weights."""
    for attribute in ("out_features", "out_channels", "num_features", "embedding_dim", "embed_dim", "hidden_size", "d_model"):
        value = getattr(module, attribute, None)
        if isinstance(value, int) and value > 0:
            return value
    normalized_shape = getattr(module, "normalized_shape", None)
    if isinstance(normalized_shape, int) and normalized_shape > 0:
        return normalized_shape
    if isinstance(normalized_shape, (tuple, list)) and normalized_shape:
        width = math.prod(normalized_shape)
        return int(width) if width > 0 else None
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim >= 2:
        return int(weight.shape[0])
    return None


def _edge_weight_matrix(module: Any, nn: Any, torch: Any) -> Any:
    """Only expose conventional Linear/Conv channel mappings as graph edges."""
    if isinstance(module, nn.Linear):
        return module.weight
    convolution_types = tuple(
        cls for cls in (nn.Conv1d, nn.Conv2d, nn.Conv3d)
        if hasattr(nn, cls.__name__)
    )
    if isinstance(module, convolution_types) and module.groups == 1:
        return module.weight
    return None


class TorchModelAdapter:
    """Inspect torch.nn.Module without fabricating unit activations or graph edges."""

    def __init__(self, max_nodes_per_layer: int = 64, max_edges: int = 5000):
        if max_nodes_per_layer < 1 or max_edges < 0:
            raise ValueError("visualization limits must be positive")
        self.max_nodes_per_layer = max_nodes_per_layer
        self.max_edges = max_edges

    def capture(
        self,
        model: Any,
        *,
        sample_input: Any = None,
        training_step: int | None = None,
        metrics: dict[str, float | None] | None = None,
    ) -> NeuralFieldSnapshot:
        try:
            import torch
            from torch import nn
        except ImportError as error:
            raise RuntimeError("PyTorch is required for TorchModelAdapter") from error
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")

        leaf_modules = [
            (name or "__root__", module)
            for name, module in model.named_modules()
            if not any(module.children())
        ]
        activations: dict[str, dict[str, Any]] = {}
        handles = []
        # Preserve mixed train/eval states exactly. model.train(flag) would overwrite
        # intentionally frozen/eval submodule states.
        training_states = {module: module.training for module in model.modules()}

        if sample_input is not None:
            for name, module in leaf_modules:
                def hook(_module, _inputs, output, layer_name=name):
                    tensor = output[0] if isinstance(output, (tuple, list)) and output else output
                    if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
                        return
                    detached = tensor.detach().float()
                    # For standard batch-first layers, dimension 1 is the output
                    # feature/channel axis. Keep per-feature statistics, not one
                    # layer-wide mean copied onto every displayed unit.
                    if detached.ndim >= 2:
                        reduce_dims = tuple(index for index in range(detached.ndim) if index != 1)
                        per_unit = detached.mean(dim=reduce_dims) if reduce_dims else detached
                        activations[layer_name] = {
                            "shape": list(detached.shape),
                            "units": [
                                {
                                    "mean": _number(value.cpu().item()),
                                    "std": _number(detached.select(1, index).std(unbiased=False).cpu().item()),
                                    "min": _number(detached.select(1, index).min().cpu().item()),
                                    "max": _number(detached.select(1, index).max().cpu().item()),
                                }
                                for index, value in enumerate(per_unit)
                            ],
                            "summary": {
                                "mean": _number(detached.mean().cpu().item()),
                                "std": _number(detached.std(unbiased=False).cpu().item()),
                                "min": _number(detached.min().cpu().item()),
                                "max": _number(detached.max().cpu().item()),
                            },
                        }
                    else:
                        activations[layer_name] = {
                            "shape": list(detached.shape),
                            "units": [],
                            "summary": {
                                "mean": _number(detached.mean().cpu().item()),
                                "std": _number(detached.std(unbiased=False).cpu().item()),
                                "min": _number(detached.min().cpu().item()),
                                "max": _number(detached.max().cpu().item()),
                            },
                        }

                handles.append(module.register_forward_hook(hook))

            try:
                model.eval()
                with torch.no_grad():
                    if isinstance(sample_input, dict):
                        model(**sample_input)
                    elif isinstance(sample_input, (tuple, list)):
                        model(*sample_input)
                    else:
                        model(sample_input)
            finally:
                for handle in handles:
                    handle.remove()
                for module, was_training in training_states.items():
                    module.training = was_training

        layers: list[dict[str, Any]] = []
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        feature_layers: list[tuple[int, int]] = []

        for layer_index, (name, module) in enumerate(leaf_modules):
            parameters = sum(parameter.numel() for parameter in module.parameters(recurse=False))
            weight = getattr(module, "weight", None)
            out_features = _output_width(module, torch)
            edge_matrix = _edge_weight_matrix(module, nn, torch)
            activation = activations.get(name)
            unit_stats = activation.get("units", []) if activation else []
            inferred_count = out_features or len(unit_stats)
            count = min(inferred_count, self.max_nodes_per_layer)
            layers.append({
                "id": name,
                "index": layer_index,
                "module_type": type(module).__name__,
                "parameter_count": int(parameters),
                "output_features": out_features,
                "activation": activation.get("summary") if activation else None,
                "activation_status": "captured" if activation else "not_captured",
                "visualized_units": count,
            })

            for unit_index in range(count):
                unit = unit_stats[unit_index] if unit_index < len(unit_stats) else None
                magnitude = unit.get("mean") if unit else None
                y = 0.0 if count == 1 else 2.0 * unit_index / (count - 1) - 1.0
                nodes.append({
                    "id": _node_id(layer_index, unit_index),
                    "layer": name,
                    "layer_index": layer_index,
                    "unit_index": unit_index,
                    "coordinates": [
                        float(layer_index), y, 0.0,
                        magnitude if magnitude is not None else 0.0,
                    ],
                    "w_source": "captured_unit_activation_mean" if magnitude is not None else "layout_default",
                    "activation": magnitude,
                    "activation_stats": unit,
                    "activation_status": "captured" if magnitude is not None else "not_captured",
                })

            if count:
                feature_layers.append((layer_index, count))

            if not (
                isinstance(edge_matrix, torch.Tensor)
                and edge_matrix.ndim >= 2
                and len(edges) < self.max_edges
            ):
                continue

            # Connect only to a prior layer whose represented feature count matches
            # this module's actual input-channel/feature dimension. Intervening
            # activation/pooling modules are skipped; unknown shapes produce no edges.
            input_count = int(edge_matrix.shape[1])
            source = next(
                ((source_index, source_count) for source_index, source_count in reversed(feature_layers[:-1])
                 if source_count == input_count),
                None,
            )
            if source is None:
                continue
            source_index, source_count = source
            matrix = edge_matrix.detach().float()
            reduce_dims = tuple(range(2, matrix.ndim))
            if reduce_dims:
                matrix = matrix.mean(dim=reduce_dims)
            for out_index in range(min(int(matrix.shape[0]), count)):
                for in_index in range(min(input_count, source_count)):
                    if len(edges) >= self.max_edges:
                        break
                    value = _number(matrix[out_index, in_index].cpu().item())
                    edges.append({
                        "source": _node_id(source_index, in_index),
                        "target": _node_id(layer_index, out_index),
                        "weight": value,
                        "weight_status": "captured" if value is not None else "unavailable",
                        "weight_semantics": "signed_parameter_mean_over_kernel" if reduce_dims else "signed_parameter",
                    })

        digest = hashlib.sha256(
            repr([(name, type(module).__name__) for name, module in leaf_modules]).encode()
        ).hexdigest()
        now = datetime.now(timezone.utc)
        return NeuralFieldSnapshot(
            snapshot_id=f"torch-{digest[:12]}-{now.timestamp():.6f}",
            created_at=now.isoformat(),
            model_type="pytorch",
            architecture=type(model).__name__,
            layers=layers,
            nodes=nodes,
            edges=edges,
            training_step=training_step,
            metrics=metrics or {},
            provenance={
                "adapter": "TorchModelAdapter",
                "topology_source": "named_modules",
                "activation_source": "explicit_forward_pass" if sample_input is not None else "not_requested",
                "edge_weight_source": "model_parameters",
                "coordinate_semantics": "visualization_embedding_not_model_dimension",
                "edge_policy": "only_connect_when_prior_feature_width_matches_input_width",
            },
        )


class SklearnMLPAdapter:
    """Extract topology and actual coefficients from a fitted sklearn MLP."""

    def __init__(self, max_nodes_per_layer: int = 64, max_edges: int = 5000):
        if max_nodes_per_layer < 1 or max_edges < 0:
            raise ValueError("visualization limits must be positive")
        self.max_nodes_per_layer = max_nodes_per_layer
        self.max_edges = max_edges

    def capture(
        self,
        model: Any,
        *,
        training_step: int | None = None,
        metrics: dict[str, float | None] | None = None,
    ) -> NeuralFieldSnapshot:
        coefs = getattr(model, "coefs_", None)
        if coefs is None or len(coefs) == 0:
            raise ValueError("model must be a fitted sklearn MLP with coefs_")
        layers: list[dict[str, Any]] = []
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        widths = [int(coefs[0].shape[0])] + [int(matrix.shape[1]) for matrix in coefs]
        for layer_index, width in enumerate(widths):
            count = min(width, self.max_nodes_per_layer)
            layers.append({
                "id": f"layer-{layer_index}",
                "index": layer_index,
                "module_type": "MLP",
                "parameter_count": (
                    int(coefs[layer_index - 1].shape[1] * coefs[layer_index - 1].shape[0])
                    if layer_index > 0 else 0
                ),
                "output_features": width,
                "activation_status": "not_captured",
                "visualized_units": count,
            })
            for unit_index in range(count):
                y = 0.0 if count == 1 else 2.0 * unit_index / (count - 1) - 1.0
                nodes.append({
                    "id": _node_id(layer_index, unit_index),
                    "layer": f"layer-{layer_index}",
                    "layer_index": layer_index,
                    "unit_index": unit_index,
                    "coordinates": [float(layer_index), y, 0.0, 0.0],
                    "w_source": "layout_default",
                    "activation": None,
                    "activation_status": "not_captured",
                })

        for layer_index, matrix in enumerate(coefs, 1):
            rows, columns = matrix.shape
            if rows != widths[layer_index - 1] or columns != widths[layer_index]:
                raise ValueError("inconsistent sklearn MLP coefficient topology")
            for out_index in range(min(int(columns), self.max_nodes_per_layer)):
                for in_index in range(min(int(rows), self.max_nodes_per_layer)):
                    if len(edges) >= self.max_edges:
                        break
                    value = _number(matrix[in_index, out_index])
                    edges.append({
                        "source": _node_id(layer_index - 1, in_index),
                        "target": _node_id(layer_index, out_index),
                        "weight": value,
                        "weight_status": "captured" if value is not None else "unavailable",
                        "weight_semantics": "signed_parameter",
                    })

        now = datetime.now(timezone.utc)
        return NeuralFieldSnapshot(
            snapshot_id=f"sklearn-{now.timestamp():.6f}",
            created_at=now.isoformat(),
            model_type="scikit-learn",
            architecture=type(model).__name__,
            layers=layers,
            nodes=nodes,
            edges=edges,
            training_step=training_step,
            metrics=metrics or {},
            provenance={
                "adapter": "SklearnMLPAdapter",
                "topology_source": "coefs_",
                "edge_weight_source": "coefs_",
                "activation_source": "not_exposed_by_adapter",
                "coordinate_semantics": "visualization_embedding_not_model_dimension",
            },
        )
