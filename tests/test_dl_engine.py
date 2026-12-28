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
    assert result.metadata["device"] == "cpu"
    assert (tmp_path / "models" / "dl-smoke-001.pt").is_file()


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
