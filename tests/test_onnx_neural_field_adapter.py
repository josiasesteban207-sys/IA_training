import numpy as np
import pytest


def make_tiny_onnx_model(onnx):
    from onnx import TensorProto, helper, numpy_helper

    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 4, 4])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])

    conv_weights = np.asarray([[[[2.0]]], [[[3.0]]]], dtype=np.float32)
    dense_weights = np.arange(24, dtype=np.float32).reshape(8, 3) / 10.0
    bias = np.asarray([[0.1, 0.2, 0.3]], dtype=np.float32)
    reshape_shape = np.asarray([1, 8], dtype=np.int64)

    initializers = [
        numpy_helper.from_array(conv_weights, "conv_weights"),
        numpy_helper.from_array(dense_weights, "dense_weights"),
        numpy_helper.from_array(bias, "bias"),
        numpy_helper.from_array(reshape_shape, "reshape_shape"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "conv_weights"], ["conv_out"], name="conv"),
        helper.make_node("Relu", ["conv_out"], ["relu_out"], name="relu"),
        helper.make_node(
            "MaxPool", ["relu_out"], ["pool_out"], name="pool",
            kernel_shape=[2, 2], strides=[2, 2],
        ),
        helper.make_node(
            "Reshape", ["pool_out", "reshape_shape"], ["flat_out"], name="flatten",
        ),
        helper.make_node("MatMul", ["flat_out", "dense_weights"], ["dense_out"], name="dense"),
        helper.make_node("Add", ["dense_out", "bias"], ["output"], name="classifier_bias"),
    ]
    graph = helper.make_graph(nodes, "tiny-cnn", [x], [y], initializer=initializers)
    model = helper.make_model(
        graph,
        producer_name="adapter-test",
        opset_imports=[helper.make_opsetid("", 12)],
    )
    model.ir_version = 7
    return model, conv_weights, dense_weights


def test_onnx_adapter_extracts_shapes_parameters_and_real_edges(tmp_path):
    onnx = pytest.importorskip("onnx")
    from core.visualization.neural_field import OnnxModelAdapter

    model, _conv_weights, dense_weights = make_tiny_onnx_model(onnx)
    path = tmp_path / "tiny.onnx"
    onnx.save(model, path)

    snapshot = OnnxModelAdapter().capture(path)

    assert snapshot.model_type == "onnx"
    assert snapshot.architecture == "ONNX graph (adapter-test)"
    assert [layer["module_type"] for layer in snapshot.layers] == [
        "Conv", "Relu", "MaxPool", "Reshape", "MatMul", "Add"
    ]
    assert [layer["output_features"] for layer in snapshot.layers] == [2, 2, 2, 8, 3, 3]
    assert sum(layer["parameter_count"] for layer in snapshot.layers) == 29
    assert snapshot.provenance["activation_source"] == "not_captured_runtime_inference_not_requested"
    assert snapshot.provenance["training_history_source"] == "not_available_in_onnx_graph"

    weighted = [edge for edge in snapshot.edges if edge["weight_status"] == "captured"]
    assert len(weighted) == 24
    assert weighted[0]["weight"] == pytest.approx(float(dense_weights[0, 0]))
    assert weighted[0]["weight_semantics"] == "signed_parameter"
    assert all(edge["weight"] is None for edge in snapshot.edges if edge["weight_status"] == "not_applicable")
    assert all(node["activation"] is None for node in snapshot.nodes)


def test_onnx_adapter_respects_visualization_limits():
    onnx = pytest.importorskip("onnx")
    from core.visualization.neural_field import OnnxModelAdapter

    model, _conv_weights, _dense_weights = make_tiny_onnx_model(onnx)
    snapshot = OnnxModelAdapter(max_nodes_per_layer=2, max_edges=3).capture(model)

    assert all(layer["visualized_units"] <= 2 for layer in snapshot.layers)
    assert len(snapshot.edges) <= 3


def test_onnx_adapter_rejects_invalid_model_input():
    onnx = pytest.importorskip("onnx")
    from core.visualization.neural_field import OnnxModelAdapter

    with pytest.raises(TypeError):
        OnnxModelAdapter().capture(object())


def test_onnx_adapter_requires_optional_dependency(monkeypatch):
    # The public adapter module itself must remain importable without ONNX installed.
    from core.visualization.neural_field import OnnxModelAdapter

    def missing_import(_name, *args, **kwargs):
        raise ImportError("simulated missing onnx")

    import builtins
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "onnx" or name.startswith("onnx."):
            return missing_import(name, *args, **kwargs)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(RuntimeError, match="onnx is required"):
        OnnxModelAdapter().capture("unused.onnx")

def test_onnx_adapter_recovers_matmul_weights_through_constant_reshape():
    onnx = pytest.importorskip("onnx")
    from onnx import numpy_helper
    from core.visualization.neural_field import OnnxModelAdapter

    model, _conv_weights, dense_weights = make_tiny_onnx_model(onnx)
    graph = model.graph
    # Keep the source matrix as an initializer: the Reshape consumes this
    # constant tensor, and MatMul consumes only the reshaped graph value.
    graph.initializer.append(
        numpy_helper.from_array(np.asarray([8, 3], dtype=np.int64), "dense_shape")
    )
    matmul = next(node for node in graph.node if node.op_type == "MatMul")
    matmul.input[1] = "dense_weights_reshaped"
    reshape = onnx.helper.make_node(
        "Reshape",
        ["dense_weights", "dense_shape"],
        ["dense_weights_reshaped"],
        name="reshape_dense_weights",
    )
    matmul_index = list(graph.node).index(matmul)
    graph.node.insert(matmul_index, reshape)

    snapshot = OnnxModelAdapter().capture(model)
    weighted = [
        edge for edge in snapshot.edges
        if edge["weight_status"] == "captured"
        and edge["weight_semantics"] == "signed_parameter"
    ]

    assert len(weighted) == 24
    assert weighted[0]["weight"] == pytest.approx(float(dense_weights[0, 0]))
    assert weighted[0]["parameter_tensor"] == "dense_weights"
    assert weighted[0]["parameter_tensor_view"] == "dense_weights_reshaped"


def test_onnx_adapter_marks_elementwise_add_dependencies():
    onnx = pytest.importorskip("onnx")
    from core.visualization.neural_field import OnnxModelAdapter

    model, _conv_weights, _dense_weights = make_tiny_onnx_model(onnx)
    snapshot = OnnxModelAdapter().capture(model)
    add_edges = [
        edge for edge in snapshot.edges
        if edge.get("weight_semantics") == "elementwise_feature_dependency"
    ]

    assert len(add_edges) == 3
    assert all(edge["operator"] == "Add" for edge in add_edges)
    assert all(edge["weight"] is None for edge in add_edges)
