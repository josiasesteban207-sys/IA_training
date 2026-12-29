import json, math
import pytest
from core.visualization.neural_field.projection import project_4d_to_3d, rotate_4d
from core.visualization.neural_field.schema import NeuralFieldSnapshot
from core.visualization.neural_field.timeline import SnapshotTimeline


def make_snapshot(step=0):
    return NeuralFieldSnapshot(snapshot_id=f"s-{step}", created_at="2026-12-29T00:00:00+00:00", model_type="test", architecture="TinyNet",
        nodes=[{"id": "a", "coordinates": [0, 0, 0, 0], "activation": None}], edges=[], training_step=step,
        provenance={"activation_source": "not_captured"})


def test_four_dimensional_rotation_preserves_norm():
    point = (1.0, 2.0, 3.0, 4.0); rotated = rotate_4d(point, math.pi / 3, "xw")
    assert sum(v*v for v in rotated) == pytest.approx(sum(v*v for v in point))


def test_rotation_rejects_invalid_plane():
    with pytest.raises(ValueError): rotate_4d((0, 0, 0, 0), 1.0, "ab")


def test_projection_is_perspective_and_rejects_plane():
    assert project_4d_to_3d((1, 2, 3, 0), 4) == pytest.approx((1, 2, 3))
    with pytest.raises(ValueError): project_4d_to_3d((1, 2, 3, 4), 4)


def test_snapshot_rejects_non_finite_coordinates():
    with pytest.raises(ValueError): NeuralFieldSnapshot("bad", "now", "test", "model", nodes=[{"id":"a", "coordinates":[0,0,float("nan"),0], "activation":None}])


def test_snapshot_rejects_dangling_edges():
    with pytest.raises(ValueError): NeuralFieldSnapshot("bad", "now", "test", "model", nodes=[{"id":"a", "coordinates":[0,0,0,0], "activation":None}], edges=[{"source":"a", "target":"missing", "weight":0.2}])


def test_timeline_round_trip(tmp_path):
    timeline = SnapshotTimeline(tmp_path / "history" / "snapshots.jsonl"); timeline.append(make_snapshot(1)); timeline.append(make_snapshot(2))
    rows = list(timeline.read()); assert [row["training_step"] for row in rows] == [1, 2]
    target = tmp_path / "export.json"; timeline.export_json(target)
    assert json.loads(target.read_text(encoding="utf-8"))[1]["snapshot_id"] == "s-2"


def test_timeline_missing_file_is_empty():
    assert list(SnapshotTimeline("/path/that/does/not/exist/snapshots.jsonl").read()) == []
