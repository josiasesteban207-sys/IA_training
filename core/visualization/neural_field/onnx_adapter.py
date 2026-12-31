"""Evidence-backed ONNX graph adapter.

The adapter represents ONNX operator outputs as feature/channel nodes when their
shapes are known. It never infers training history or fabricates activations.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
import os
from typing import Any


class OnnxModelAdapter:
    """Extract operator topology and stored floating-point parameters from ONNX."""

    _PASSTHROUGH_OPS = {"Relu", "MaxPool", "AveragePool", "Identity", "BatchNormalization", "Add"}
    _FLOAT_DTYPES = {"f"}

    def __init__(self, max_nodes_per_layer: int = 64, max_edges: int = 5000):
        if max_nodes_per_layer < 1 or max_edges < 0:
            raise ValueError("visualization limits must be positive")
        self.max_nodes_per_layer = max_nodes_per_layer
        self.max_edges = max_edges

    @staticmethod
    def _shape(value_info: Any) -> list[int | str] | None:
        try:
            dimensions = value_info.type.tensor_type.shape.dim
        except AttributeError:
            return None
        result: list[int | str] = []
        for dimension in dimensions:
            if dimension.HasField("dim_value") and dimension.dim_value > 0:
                result.append(int(dimension.dim_value))
            elif dimension.dim_param:
                result.append(str(dimension.dim_param))
            else:
                result.append("?")
        return result

    @staticmethod
    def _attributes(node: Any, onnx: Any) -> dict[str, Any]:
        result = {}
        for attribute in node.attribute:
            value = onnx.helper.get_attribute_value(attribute)
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            elif hasattr(value, "tolist"):
                value = value.tolist()
            elif isinstance(value, tuple):
                value = list(value)
            result[attribute.name] = value
        return result

    @staticmethod
    def _width(shape: list[int | str] | None, op_type: str) -> int | None:
        if not shape or any(not isinstance(value, int) for value in shape):
            return None
        if len(shape) >= 3 and op_type in {
            "Conv", "Relu", "MaxPool", "AveragePool", "BatchNormalization",
            "Identity", "Add",
        }:
            return int(shape[1])
        if len(shape) >= 2:
            return int(shape[-1])
        return None

    @staticmethod
    def _safe_float(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None

    def capture(
        self,
        model: Any,
        *,
        training_step: int | None = None,
        metrics: dict[str, float | None] | None = None,
    ):
        """Capture from an ONNX ModelProto or filesystem path.

        ONNX is an optional import for this adapter. Runtime inference is deliberately
        separate: this method inspects graph metadata and stored initializers only.
        """
        try:
            import onnx
            from onnx import numpy_helper
        except ImportError as error:
            raise RuntimeError("onnx is required for OnnxModelAdapter") from error

        if isinstance(model, (str, bytes, os.PathLike)):
            model_proto = onnx.load(os.fspath(model))
        elif isinstance(model, onnx.ModelProto):
            model_proto = model
        else:
            raise TypeError("model must be an ONNX ModelProto or filesystem path")

        onnx.checker.check_model(model_proto)
        try:
            model_proto = onnx.shape_inference.infer_shapes(model_proto)
        except Exception:
            # Preserve declared graph metadata when an operator has no shape-inference
            # implementation. Unknown dimensions remain explicitly unknown.
            pass

        from .schema import NeuralFieldSnapshot

        graph = model_proto.graph
        shape_by_tensor: dict[str, list[int | str] | None] = {}
        for item in list(graph.input) + list(graph.value_info) + list(graph.output):
            shape_by_tensor[item.name] = self._shape(item)

        initializers = {item.name: item for item in graph.initializer}
        initializer_arrays = {
            name: numpy_helper.to_array(tensor)
            for name, tensor in initializers.items()
        }
        # Track constants through shape-only operators such as Reshape. This lets
        # MatMul recover real stored weights when an exporter reshapes them first.
        constant_tensors = dict(initializer_arrays)
        constant_origins = {name: name for name in initializer_arrays}

        layers: list[dict[str, Any]] = []
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        tensor_nodes: dict[str, tuple[int, int, list[str]]] = {}

        for layer_index, operator in enumerate(graph.node):
            op_type = operator.op_type
            operator_name = operator.name or f"{op_type}_{layer_index}"
            output_name = operator.output[0] if operator.output else ""
            output_shape = shape_by_tensor.get(output_name)
            width = self._width(output_shape, op_type)
            count = min(width, self.max_nodes_per_layer) if width is not None else 1
            ids = []
            for unit_index in range(count):
                node_id = f"onnx-layer-{layer_index}-unit-{unit_index}"
                ids.append(node_id)
                y = 0.0 if count == 1 else 2.0 * unit_index / (count - 1) - 1.0
                nodes.append({
                    "id": node_id,
                    "layer": operator_name,
                    "layer_index": layer_index,
                    "unit_index": unit_index,
                    "operator_type": op_type,
                    "coordinates": [float(layer_index), y, 0.0, 0.0],
                    "w_source": "layout_default",
                    "activation": None,
                    "activation_status": "not_captured",
                    "representation": "output_feature_or_channel" if width is not None else "operator",
                })
            if output_name:
                tensor_nodes[output_name] = (layer_index, width or 1, ids)

            attributes = self._attributes(operator, onnx)

            # Resolve constant Reshape outputs before inspecting this operator.
            if op_type == "Reshape" and len(operator.input) >= 2 and output_name:
                source_constant = constant_tensors.get(operator.input[0])
                target_constant = constant_tensors.get(operator.input[1])
                if source_constant is not None and target_constant is not None:
                    try:
                        requested_shape = [int(value) for value in target_constant.reshape(-1)]
                        if not bool(attributes.get("allowzero", 0)):
                            requested_shape = [
                                int(source_constant.shape[index])
                                if value == 0 and index < source_constant.ndim else value
                                for index, value in enumerate(requested_shape)
                            ]
                        if requested_shape.count(-1) <= 1 and all(value >= -1 for value in requested_shape):
                            constant_tensors[output_name] = source_constant.reshape(tuple(requested_shape))
                            constant_origins[output_name] = constant_origins.get(
                                operator.input[0], operator.input[0]
                            )
                    except (ValueError, TypeError, IndexError):
                        # An unsupported or invalid constant reshape remains unresolved.
                        pass

            parameter_tensors = []
            parameter_count = 0
            for input_name in operator.input:
                tensor = initializers.get(input_name)
                if tensor is None:
                    continue
                array = initializer_arrays[input_name]
                is_float = getattr(array.dtype, "kind", None) in self._FLOAT_DTYPES
                count_values = int(array.size) if is_float else 0
                parameter_count += count_values
                parameter_tensors.append({
                    "name": input_name,
                    "shape": list(tensor.dims),
                    "dtype": onnx.TensorProto.DataType.Name(tensor.data_type),
                    "element_count": int(array.size),
                    "parameter_count": count_values,
                    "role": "floating_parameter" if is_float else "constant_or_shape",
                })

            layers.append({
                "id": operator_name,
                "index": layer_index,
                "module_type": op_type,
                "parameter_count": parameter_count,
                "parameter_tensors": parameter_tensors,
                "input_tensors": list(operator.input),
                "output_tensors": list(operator.output),
                "output_shape": output_shape,
                "output_features": width,
                "attributes": attributes,
                "activation_status": "not_captured",
                "visualized_units": count,
            })

            # Preserve only provable identity dependencies through operators whose
            # semantics preserve feature/channel indexing.
            if op_type in self._PASSTHROUGH_OPS and output_name:
                for input_name in operator.input:
                    source_info = tensor_nodes.get(input_name)
                    if source_info is None:
                        continue
                    source_layer, source_width, source_ids = source_info
                    if width is None or source_width != width:
                        continue
                    for index in range(min(len(source_ids), len(ids))):
                        if len(edges) >= self.max_edges:
                            break
                        edges.append({
                            "source": source_ids[index],
                            "target": ids[index],
                            "weight": None,
                            "weight_status": "not_applicable",
                            "weight_semantics": (
                                "elementwise_feature_dependency" if op_type == "Add"
                                else "identity_feature_dependency"
                            ),
                            "operator": op_type,
                        })

            # Conv stores [out_channels, in_channels, spatial...]; MatMul stores
            # [input_features, output_features]. Spatial kernels are averaged only
            # to provide one signed channel-to-channel summary per actual tensor pair.
            weight_name = None
            weight_array = None
            for input_name in operator.input[1:]:
                if input_name in constant_tensors:
                    candidate = constant_tensors[input_name]
                    if getattr(candidate.dtype, "kind", None) == "f" and candidate.ndim >= 2:
                        weight_name = constant_origins.get(input_name, input_name)
                        weight_array = candidate
                        break
            if weight_array is None or not operator.input:
                continue

            source_info = tensor_nodes.get(operator.input[0])
            if source_info is None:
                continue
            source_layer, source_width, source_ids = source_info

            if op_type == "Conv" and weight_array.ndim >= 3:
                output_width, input_width = int(weight_array.shape[0]), int(weight_array.shape[1])
                matrix = weight_array.mean(axis=tuple(range(2, weight_array.ndim)))
                semantics = "signed_parameter_mean_over_kernel"
                value_at = lambda out_i, in_i: matrix[out_i, in_i]
            elif op_type == "MatMul" and weight_array.ndim == 2:
                input_width, output_width = map(int, weight_array.shape)
                semantics = "signed_parameter"
                value_at = lambda out_i, in_i: weight_array[in_i, out_i]
            else:
                continue

            if source_width != input_width:
                continue
            for out_index in range(min(output_width, len(ids))):
                for in_index in range(min(input_width, len(source_ids))):
                    if len(edges) >= self.max_edges:
                        break
                    value = self._safe_float(value_at(out_index, in_index))
                    edges.append({
                        "source": source_ids[in_index],
                        "target": ids[out_index],
                        "weight": value,
                        "weight_status": "captured" if value is not None else "unavailable",
                        "weight_semantics": semantics,
                        "parameter_tensor": weight_name,
                        "parameter_tensor_view": (
                            operator.input[1] if len(operator.input) > 1
                            and operator.input[1] != weight_name else None
                        ),
                    })

        digest = hashlib.sha256(model_proto.SerializeToString()).hexdigest()
        now = datetime.now(timezone.utc)
        producer = model_proto.producer_name or "unknown"
        architecture = f"ONNX graph ({producer})"
        return NeuralFieldSnapshot(
            snapshot_id=f"onnx-{digest[:12]}-{now.timestamp():.6f}",
            created_at=now.isoformat(),
            model_type="onnx",
            architecture=architecture,
            layers=layers,
            nodes=nodes,
            edges=edges,
            training_step=training_step,
            metrics=metrics or {},
            provenance={
                "adapter": "OnnxModelAdapter",
                "source_format": "ONNX",
                "model_sha256": digest,
                "producer_name": model_proto.producer_name,
                "producer_version": model_proto.producer_version,
                "ir_version": model_proto.ir_version,
                "opsets": [
                    {"domain": item.domain, "version": item.version}
                    for item in model_proto.opset_import
                ],
                "graph_name": graph.name,
                "graph_inputs": [
                    {"name": item.name, "shape": shape_by_tensor.get(item.name)}
                    for item in graph.input
                ],
                "graph_outputs": [
                    {"name": item.name, "shape": shape_by_tensor.get(item.name)}
                    for item in graph.output
                ],
                "activation_source": "not_captured_runtime_inference_not_requested",
                "training_history_source": "not_available_in_onnx_graph",
                "edge_weight_source": "onnx_initializers",
                "coordinate_semantics": "visualization_embedding_not_model_dimension",
                "edge_policy": "only_known_conv_matmul_weights_and_identity_feature_dependencies",
            },
        )
