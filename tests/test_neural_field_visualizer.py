import json
import math

import pytest

from core.visualization.neural_field.adapters import SklearnMLPAdapter, TorchModelAdapter
from core.visualization.neural_field.projection import project_4d_to_3d, rotate_4d
from core.visualization.neural_field.schema import NeuralFieldSnapshot
from core.visualization.neural_field.timeline import SnapshotTimeline


def make_snapshot(step=0):
    return NeuralFieldSnapshot(
        snapshot_id=f"s-{step}",
        created_at="2026-12-29T00:00:00+00:00",
        model_type="test",
        architecture="TinyNet",
        nodes=[{"id": "a", "coordinates": [0, 0, 0, 0], "activation": None}],
        edges=[],
        training_step=step,
        provenance={"activation_source": "not_captured"},
    )


def test_four_dimensional_rotation_preserves_norm():
    point = (1.0, 2.0, 3.0, 4.0)
    rotated = rotate_4d(point, math.pi / 3, "xw")
    assert sum(v * v for v in rotated) == pytest.approx(sum(v * v for v in point))


def test_rotation_rejects_invalid_plane():
    with pytest.raises(ValueError):
        rotate_4d((0, 0, 0, 0), 1.0, "ab")


def test_projection_is_perspective_and_rejects_plane():
    assert project_4d_to_3d((1, 2, 3, 0), 4) == pytest.approx((1, 2, 3))
    with pytest.raises(ValueError):
        project_4d_to_3d((1, 2, 3, 4), 4)


def test_snapshot_rejects_non_finite_coordinates():
    with pytest.raises(ValueError):
        NeuralFieldSnapshot(
            "bad", "now", "test", "model",
            nodes=[{"id": "a", "coordinates": [0, 0, float("nan"), 0], "activation": None}],
        )


def test_snapshot_rejects_dangling_edges():
    with pytest.raises(ValueError):
        NeuralFieldSnapshot(
            "bad", "now", "test", "model",
            nodes=[{"id": "a", "coordinates": [0, 0, 0, 0], "activation": None}],
            edges=[{"source": "a", "target": "missing", "weight": 0.2}],
        )


def test_timeline_round_trip(tmp_path):
    timeline = SnapshotTimeline(tmp_path / "history" / "snapshots.jsonl")
    timeline.append(make_snapshot(1))
    timeline.append(make_snapshot(2))
    rows = list(timeline.read())
    assert [row["training_step"] for row in rows] == [1, 2]
    target = tmp_path / "export.json"
    timeline.export_json(target)
    assert json.loads(target.read_text(encoding="utf-8"))[1]["snapshot_id"] == "s-2"


def test_timeline_missing_file_is_empty():
    assert list(SnapshotTimeline("/path/that/does/not/exist/snapshots.jsonl").read()) == []


def test_torch_adapter_uses_per_unit_activations_and_preserves_module_modes():
    torch = pytest.importorskip("torch")
    from torch import nn

    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    model.train()
    model[0].eval()  # Preserve a deliberately mixed module state.
    sample = torch.tensor([[1.0, 0.0, -1.0], [0.0, 2.0, 1.0]])
    snapshot = TorchModelAdapter().capture(model, sample_input=sample)

    assert model.training is True
    assert model[0].training is False
    first_layer_nodes = [node for node in snapshot.nodes if node["layer"] == "0"]
    assert len(first_layer_nodes) == 4
    assert all(node["activation_status"] == "captured" for node in first_layer_nodes)
    assert len({node["activation"] for node in first_layer_nodes}) > 1
    assert snapshot.provenance["activation_source"] == "explicit_forward_pass"
    assert snapshot.edges
    assert all(edge["source"].startswith("layer-1-unit-") for edge in snapshot.edges)


def test_torch_adapter_supports_conv3d_channel_weights_without_fabricating_edges():
    torch = pytest.importorskip("torch")
    from torch import nn

    model = nn.Sequential(
        nn.Conv3d(1, 2, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv3d(2, 3, kernel_size=3, padding=1),
    )
    sample = torch.ones((1, 1, 4, 4, 4))
    snapshot = TorchModelAdapter(max_nodes_per_layer=8).capture(model, sample_input=sample)

    conv_nodes = [node for node in snapshot.nodes if node["layer"] in {"0", "2"}]
    assert len(conv_nodes) == 5
    assert snapshot.edges
    assert all(edge["weight_status"] == "captured" for edge in snapshot.edges)
    assert all(edge["weight_semantics"] == "signed_parameter_mean_over_kernel" for edge in snapshot.edges)


def test_torch_adapter_does_not_claim_activations_without_sample_input():
    torch = pytest.importorskip("torch")
    from torch import nn

    snapshot = TorchModelAdapter().capture(nn.Sequential(nn.Linear(2, 3)))
    assert snapshot.provenance["activation_source"] == "not_requested"
    assert all(node["activation"] is None for node in snapshot.nodes)
    assert all(node["activation_status"] == "not_captured" for node in snapshot.nodes)


def test_sklearn_adapter_extracts_real_fitted_coefficients():
    sklearn = pytest.importorskip("sklearn")
    import numpy as np
    from sklearn.neural_network import MLPClassifier

    model = MLPClassifier(hidden_layer_sizes=(3,), random_state=7, solver="lbfgs", max_iter=500)
    model.fit(np.asarray([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]), np.asarray([0, 1, 1, 0]))
    snapshot = SklearnMLPAdapter().capture(model)

    assert snapshot.provenance["edge_weight_source"] == "coefs_"
    assert len(snapshot.edges) == sum(matrix.size for matrix in model.coefs_)
    assert snapshot.edges[0]["weight"] == pytest.approx(float(model.coefs_[0][0, 0]))


def test_torch_embedding_is_feature_topology_not_fabricated_dense_edges():
    torch = pytest.importorskip("torch")
    from torch import nn

    model = nn.Embedding(num_embeddings=12, embedding_dim=5)
    snapshot = TorchModelAdapter().capture(model)
    assert len(snapshot.nodes) == 5
    assert snapshot.edges == []
    assert all(node["activation_status"] == "not_captured" for node in snapshot.nodes)


def test_snapshot_rejects_missing_coordinate_and_boolean_step():
    with pytest.raises(ValueError):
        NeuralFieldSnapshot(
            "bad", "now", "test", "model",
            nodes=[{"id": "a", "coordinates": [0, 0, None, 0], "activation": None}],
        )
    with pytest.raises(TypeError):
        NeuralFieldSnapshot("bad", "now", "test", "model", training_step=True)
