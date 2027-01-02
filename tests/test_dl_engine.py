import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
PIL = pytest.importorskip("PIL")
from PIL import Image

from core.engines import TrainingEngineRegistry, TrainingRequest
from core.runtime.execution import ExecutionTarget
from core.engines.dl import PyTorchDLEngine


def _dataset(root):
    for class_index, class_name in enumerate(("circle", "square")):
        class_dir = root / class_name
        class_dir.mkdir(parents=True)
        for index in range(6):
            image = Image.new(
                "RGB",
                (24, 24),
                (220, 30 + class_index * 100, 40 + index),
            )
            image.save(class_dir / f"{index}.png")
    return root


def _request(dataset, artifacts, *, target=None, **config):
    settings = {
        "dataset_dir": str(dataset),
        "artifact_dir": str(artifacts),
        "epochs": 1,
        "batch_size": 4,
        "image_size": 16,
        "precision": "float32",
        "seed": 9,
    }
    settings.update(config)
    return TrainingRequest(
        "dl-smoke-001", "dl", config=settings,
        target=target or ExecutionTarget(device="cpu"), approved=True
    )


def test_dl_engine_trains_cpu_and_saves_checkpoint(tmp_path):
    dataset = _dataset(tmp_path / "images")
    registry = TrainingEngineRegistry()
    registry.register(PyTorchDLEngine())

    result = registry.run(_request(dataset, tmp_path / "models"))

    assert result.status == "completed"
    assert set(result.metrics) == {"val_loss", "accuracy", "f1_macro"}
    assert result.metadata["framework"] == "pytorch"
    assert result.metadata["architecture"] == "baseline_cnn_v1"
    assert result.metadata["parameter_count"] > 0
    assert result.metadata["device"] == "cpu"
    assert result.metadata["resource_telemetry"]["sample_count"] >= 2
    assert result.metadata["resource_analysis"]["automated_changes"] is False
    assert (tmp_path / "models" / "telemetry" / "resource_runs.jsonl").is_file()
    assert (tmp_path / "models" / "dl-smoke-001.pt").is_file()
    report_path = Path(result.metadata["architecture_report_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["family"] == "dl"
    assert report["architecture"]["name"] == "baseline_cnn_v1"
    assert report["parameter_count"] == result.metadata["parameter_count"]


def test_dl_engine_requires_approval(tmp_path):
    dataset = _dataset(tmp_path / "images")
    request = _request(dataset, tmp_path / "models")
    request = TrainingRequest(
        request.experiment_id, request.model_family,
        config=request.config, approved=False,
    )
    registry = TrainingEngineRegistry()
    registry.register(PyTorchDLEngine())

    with pytest.raises(PermissionError, match="aprobar"):
        registry.run(request)


def test_dl_engine_rejects_existing_checkpoint_before_training(tmp_path):
    dataset = _dataset(tmp_path / "images")
    artifacts = tmp_path / "models"
    artifacts.mkdir()
    (artifacts / "dl-smoke-001.pt").write_text("keep", encoding="utf-8")
    engine = PyTorchDLEngine()

    with pytest.raises(FileExistsError, match="ya existe"):
        engine.validate(_request(dataset, artifacts))



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA no está disponible")
def test_dl_engine_trains_with_cuda_when_requested(tmp_path):
    dataset = _dataset(tmp_path / "images")
    registry = TrainingEngineRegistry()
    registry.register(PyTorchDLEngine())

    result = registry.run(
        _request(
            dataset,
            tmp_path / "cuda-models",
            target=ExecutionTarget(device="cuda"),
        )
    )

    assert result.metadata["device"].startswith("cuda")
    assert result.metadata["precision"] == "float32"
    assert result.metadata["cuda_peak_allocated_bytes"] > 0

def test_dl_engine_preflight_reports_steps_storage_and_unknown_memory(tmp_path):
    dataset = _dataset(tmp_path / "images")
    request = _request(dataset, tmp_path / "models", epochs=2, batch_size=4)
    engine = PyTorchDLEngine()

    engine.validate(request)
    result = TrainingEngineRegistry()
    result.register(engine)
    trained = result.run(request)
    forecast = trained.metadata["resource_preflight"]

    assert forecast["dataset_samples"] == 12
    assert forecast["training_samples"] == 8
    assert forecast["steps_per_epoch"] == 2
    assert forecast["total_steps"] == 4
    assert forecast["dataset_bytes"] > 0
    assert forecast["estimated_checkpoint_bytes"] > 0
    assert forecast["required_free_bytes_with_margin"] > forecast["estimated_checkpoint_bytes"]
    assert forecast["estimated_duration_seconds"] is None
    assert forecast["predicted_peak_ram_bytes"] is None
    assert forecast["predicted_peak_vram_bytes"] is None
    assert trained.metadata["training_duration_seconds"] > 0
    assert trained.metadata["training_elapsed_seconds"] > 0
    assert trained.metadata["measured_steps_per_second"] > 0


def test_dl_engine_persists_calibration_and_reuses_after_three_runs(tmp_path):
    dataset = _dataset(tmp_path / "images")
    artifacts = tmp_path / "models"
    calibration = tmp_path / "history" / "dl.jsonl"
    registry = TrainingEngineRegistry()
    registry.register(PyTorchDLEngine())

    for index in range(3):
        settings = {
            "dataset_dir": str(dataset),
            "artifact_dir": str(artifacts),
            "calibration_path": str(calibration),
            "epochs": 1,
            "batch_size": 4,
            "image_size": 16,
            "precision": "float32",
            "seed": 9,
        }
        request = TrainingRequest(
            f"dl-cal-{index}", "dl", config=settings,
            target=ExecutionTarget(device="cpu"), approved=True,
        )
        result = registry.run(request)
        assert result.metadata["telemetry_warning"] is None

    next_request = TrainingRequest(
        "dl-cal-next", "dl",
        config={
            "dataset_dir": str(dataset),
            "artifact_dir": str(artifacts),
            "calibration_path": str(calibration),
            "epochs": 1,
            "batch_size": 4,
            "image_size": 16,
            "precision": "float32",
            "seed": 9,
        },
        target=ExecutionTarget(device="cpu"), approved=True,
    )
    next_result = registry.run(next_request)
    forecast = next_result.metadata["resource_preflight"]
    assert forecast["calibration_samples"] >= 3
    assert forecast["duration_calibrated"] is True
    assert forecast["estimated_duration_seconds"] is not None


def test_dl_engine_records_opt_in_neural_field_epoch_snapshots(tmp_path):
    import json

    dataset = _dataset(tmp_path / "images")
    artifacts = tmp_path / "models"
    registry = TrainingEngineRegistry()
    registry.register(PyTorchDLEngine())

    result = registry.run(_request(
        dataset,
        artifacts,
        neural_field_enabled=True,
        neural_field_capture_activations=True,
        neural_field_capture_interval=1,
    ))

    timeline_path = artifacts / "telemetry" / "neural_field.jsonl"
    assert result.metadata["neural_field_enabled"] is True
    assert result.metadata["neural_field_warning"] is None
    assert result.metadata["neural_field_timeline_path"] == str(timeline_path)
    snapshots = [json.loads(line) for line in timeline_path.read_text(encoding="utf-8").splitlines()]
    assert len(snapshots) == 1
    assert snapshots[0]["training_step"] == 1
    assert snapshots[0]["provenance"]["activation_source"] == "explicit_forward_pass"
    assert snapshots[0]["nodes"]
    assert snapshots[0]["edges"]
    assert "sample_input" not in json.dumps(snapshots[0])

    # The viewer consumes the exported JSON array, not the append-only JSONL file.
    from core.visualization.neural_field import SnapshotTimeline

    viewer_export = artifacts / "telemetry" / "neural_field.json"
    SnapshotTimeline(timeline_path).export_json(viewer_export)
    viewer_snapshots = json.loads(viewer_export.read_text(encoding="utf-8"))
    assert len(viewer_snapshots) == 1
    assert viewer_snapshots[0]["snapshot_id"] == snapshots[0]["snapshot_id"]
    assert viewer_snapshots[0]["nodes"] and viewer_snapshots[0]["edges"]


def test_dl_engine_requires_neural_field_opt_in_for_activation_capture(tmp_path):
    dataset = _dataset(tmp_path / "images")
    request = _request(
        dataset,
        tmp_path / "models",
        neural_field_capture_activations=True,
    )
    with pytest.raises(ValueError, match="requiere neural_field_enabled"):
        PyTorchDLEngine().validate(request)



def test_dl_engine_trains_configurable_compact_cnn_v2(tmp_path):
    dataset = _dataset(tmp_path / "images")
    registry = TrainingEngineRegistry()
    registry.register(PyTorchDLEngine())

    result = registry.run(_request(
        dataset,
        tmp_path / "compact-models",
        architecture="compact_cnn_v2",
        architecture_channels=[16, 32],
        architecture_batch_norm=True,
        architecture_dropout=0.1,
    ))

    assert result.status == "completed"
    assert result.metadata["architecture"] == "compact_cnn_v2"
    assert result.metadata["architecture_config"]["channels"] == [16, 32]
    assert result.metadata["architecture_config"]["batch_norm"] is True
    assert result.metadata["parameter_count"] > 0


def test_dl_engine_rejects_cnn_depth_incompatible_with_image_size(tmp_path):
    dataset = _dataset(tmp_path / "images")
    request = _request(
        dataset,
        tmp_path / "models",
        image_size=16,
        architecture="compact_cnn_v2",
        architecture_channels=[16, 32, 64, 128, 256],
    )

    with pytest.raises(ValueError, match="demasiado pequeño"):
        PyTorchDLEngine().validate(request)
