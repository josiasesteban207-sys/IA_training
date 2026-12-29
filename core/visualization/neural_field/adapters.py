"""Evidence-backed adapters for PyTorch modules and fitted sklearn MLPs."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib, math
from typing import Any
from .schema import NeuralFieldSnapshot


def _number(value: Any) -> float | None:
    try: result = float(value)
    except (TypeError, ValueError, RuntimeError): return None
    return result if math.isfinite(result) else None


def _node_id(layer: int, index: int) -> str: return f"layer-{layer}-unit-{index}"


class TorchModelAdapter:
    """Inspect torch.nn.Module; activations require an explicit sample_input."""
    def __init__(self, max_nodes_per_layer: int = 64, max_edges: int = 5000):
        if max_nodes_per_layer < 1 or max_edges < 0: raise ValueError("visualization limits must be positive")
        self.max_nodes_per_layer, self.max_edges = max_nodes_per_layer, max_edges

    def capture(self, model: Any, *, sample_input: Any = None, training_step: int | None = None,
                metrics: dict[str, float | None] | None = None) -> NeuralFieldSnapshot:
        try:
            import torch
            from torch import nn
        except ImportError as error: raise RuntimeError("PyTorch is required for TorchModelAdapter") from error
        if not isinstance(model, nn.Module): raise TypeError("model must be a torch.nn.Module")
        activations: dict[str, dict[str, Any]] = {}; handles = []
        leaf_modules = [(name, module) for name, module in model.named_modules() if name and not any(True for _ in module.children())]
        if sample_input is not None:
            for name, module in leaf_modules:
                def hook(_module, _inputs, output, layer_name=name):
                    tensor = output[0] if isinstance(output, (tuple, list)) and output else output
                    if isinstance(tensor, torch.Tensor):
                        detached = tensor.detach().float()
                        activations[layer_name] = {"shape": list(detached.shape), "mean": _number(detached.mean().cpu().item()),
                            "std": _number(detached.std(unbiased=False).cpu().item()), "min": _number(detached.min().cpu().item()),
                            "max": _number(detached.max().cpu().item())}
                handles.append(module.register_forward_hook(hook))
            was_training = model.training
            try:
                model.eval()
                with torch.no_grad():
                    if isinstance(sample_input, dict): model(**sample_input)
                    elif isinstance(sample_input, (tuple, list)): model(*sample_input)
                    else: model(sample_input)
            finally:
                for handle in handles: handle.remove()
                model.train(was_training)
        layers, nodes, edges = [], [], []
        for layer_index, (name, module) in enumerate(leaf_modules):
            parameters = sum(parameter.numel() for parameter in module.parameters(recurse=False))
            weight = getattr(module, "weight", None)
            out_features = int(weight.shape[0]) if isinstance(weight, torch.Tensor) and weight.ndim else None
            activation = activations.get(name); shape = activation.get("shape") if activation else None
            inferred_count = out_features or (int(shape[1]) if shape and len(shape) > 1 else 1)
            count = max(1, min(inferred_count, self.max_nodes_per_layer))
            layers.append({"id": name, "index": layer_index, "module_type": type(module).__name__,
                "parameter_count": int(parameters), "output_features": out_features, "activation": activation,
                "activation_status": "captured" if activation else "not_captured"})
            magnitude = activation.get("mean") if activation else None
            for unit_index in range(count):
                y = 0.0 if count == 1 else 2.0 * unit_index / (count - 1) - 1.0
                nodes.append({"id": _node_id(layer_index, unit_index), "layer": name, "layer_index": layer_index,
                    "unit_index": unit_index, "coordinates": [float(layer_index), y, 0.0, magnitude or 0.0],
                    "w_source": "captured_activation_mean" if magnitude is not None else "layout_default",
                    "activation": magnitude, "activation_status": "captured" if magnitude is not None else "not_captured"})
            if isinstance(weight, torch.Tensor) and weight.ndim >= 2 and layer_index > 0 and len(edges) < self.max_edges:
                matrix = weight.detach().float().abs(); reduce_dims = tuple(range(2, matrix.ndim))
                if reduce_dims: matrix = matrix.mean(dim=reduce_dims)
                previous_count = max(1, min(count, self.max_nodes_per_layer)); in_count = min(int(matrix.shape[1]), self.max_nodes_per_layer)
                for out_index in range(min(int(matrix.shape[0]), count)):
                    for in_index in range(in_count):
                        if len(edges) >= self.max_edges: break
                        value = _number(matrix[out_index, in_index].cpu().item())
                        edges.append({"source": _node_id(layer_index - 1, min(in_index, previous_count - 1)),
                            "target": _node_id(layer_index, out_index), "weight": value,
                            "weight_status": "captured" if value is not None else "unavailable"})
        digest = hashlib.sha256(repr([(name, type(module).__name__) for name, module in leaf_modules]).encode()).hexdigest()
        return NeuralFieldSnapshot(snapshot_id=f"torch-{digest[:12]}-{datetime.now(timezone.utc).timestamp():.6f}",
            created_at=datetime.now(timezone.utc).isoformat(), model_type="pytorch", architecture=type(model).__name__,
            layers=layers, nodes=nodes, edges=edges, training_step=training_step, metrics=metrics or {},
            provenance={"adapter": "TorchModelAdapter", "topology_source": "named_modules",
                "activation_source": "explicit_forward_pass" if sample_input is not None else "not_requested",
                "edge_weight_source": "model_parameters", "coordinate_semantics": "visualization_embedding_not_model_dimension"})


class SklearnMLPAdapter:
    """Extract topology and actual coefficients from a fitted sklearn MLP."""
    def capture(self, model: Any, *, training_step: int | None = None,
                metrics: dict[str, float | None] | None = None) -> NeuralFieldSnapshot:
        coefs = getattr(model, "coefs_", None)
        if coefs is None or len(coefs) == 0: raise ValueError("model must be a fitted sklearn MLP with coefs_")
        layers, nodes, edges = [], [], []
        for layer_index, matrix in enumerate(coefs):
            rows, columns = matrix.shape
            if not rows or not columns: raise ValueError("MLP coefficient matrices must be non-empty")
            layers.append({"id": f"layer-{layer_index}", "index": layer_index, "module_type": "MLP",
                "parameter_count": int(rows * columns), "input_features": int(rows), "output_features": int(columns),
                "activation_status": "not_captured"})
        widths = [int(coefs[0].shape[0])] + [int(matrix.shape[1]) for matrix in coefs]
        for layer_index, width in enumerate(widths):
            count = min(width, 64)
            for unit_index in range(count):
                y = 0.0 if count == 1 else 2.0 * unit_index / (count - 1) - 1.0
                nodes.append({"id": _node_id(layer_index, unit_index), "layer": f"layer-{layer_index}",
                    "layer_index": layer_index, "unit_index": unit_index, "coordinates": [float(layer_index), y, 0.0, 0.0],
                    "w_source": "layout_default", "activation": None, "activation_status": "not_captured"})
        for layer_index, matrix in enumerate(coefs, 1):
            for out_index in range(min(int(matrix.shape[1]), 64)):
                for in_index in range(min(int(matrix.shape[0]), 64)):
                    value = _number(matrix[in_index, out_index])
                    edges.append({"source": _node_id(layer_index - 1, in_index), "target": _node_id(layer_index, out_index),
                        "weight": value, "weight_status": "captured" if value is not None else "unavailable"})
        return NeuralFieldSnapshot(snapshot_id=f"sklearn-{datetime.now(timezone.utc).timestamp():.6f}",
            created_at=datetime.now(timezone.utc).isoformat(), model_type="scikit-learn", architecture=type(model).__name__,
            layers=layers, nodes=nodes, edges=edges, training_step=training_step, metrics=metrics or {},
            provenance={"adapter": "SklearnMLPAdapter", "topology_source": "coefs_", "edge_weight_source": "coefs_",
                "activation_source": "not_exposed_by_adapter", "coordinate_semantics": "visualization_embedding_not_model_dimension"})
