import csv

import pytest

from core.engines import TrainingEngineRegistry, TrainingRequest
from core.engines.ml import SklearnMLEngine


def _write_classification_csv(path):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["signal_a", "signal_b", "label"])
        for index in range(60):
            label = "positive" if index % 2 else "negative"
            writer.writerow([index, index % 7, label])


def _request(dataset, artifacts, **overrides):
    config = {
        "task": "classification",
        "estimator": "random_forest",
        "dataset_path": str(dataset),
        "target_column": "label",
        "artifact_dir": str(artifacts),
        "n_estimators": 20,
        "random_state": 7,
    }
    config.update(overrides)
    return TrainingRequest("ml-smoke-001", "ml", config=config, approved=True)


def test_ml_engine_trains_and_saves_a_reusable_pipeline(tmp_path):
    dataset = tmp_path / "sample.csv"
    artifacts = tmp_path / "models"
    _write_classification_csv(dataset)
    registry = TrainingEngineRegistry()
    registry.register(SklearnMLEngine())

    result = registry.run(_request(dataset, artifacts))

    assert result.status == "completed"
    assert set(result.metrics) == {"accuracy", "f1_macro", "f1_weighted"}
    assert result.metadata["framework"] == "scikit-learn"
    assert result.metadata["train_rows"] + result.metadata["test_rows"] == 60
    assert (artifacts / "ml-smoke-001.joblib").is_file()


def test_ml_engine_requires_approval_before_training(tmp_path):
    dataset = tmp_path / "sample.csv"
    _write_classification_csv(dataset)
    engine = SklearnMLEngine()
    registry = TrainingEngineRegistry()
    registry.register(engine)
    request = _request(dataset, tmp_path / "models")
    request = TrainingRequest(
        request.experiment_id, request.model_family, config=request.config, approved=False
    )

    with pytest.raises(PermissionError, match="aprobar"):
        registry.run(request)


def test_ml_engine_rejects_unsafe_experiment_id(tmp_path):
    dataset = tmp_path / "sample.csv"
    _write_classification_csv(dataset)
    engine = SklearnMLEngine()
    request = _request(dataset, tmp_path / "models")
    request = TrainingRequest(
        "../outside", "ml", config=request.config, approved=True
    )

    with pytest.raises(ValueError, match="caracteres"):
        engine.validate(request)


def test_ml_engine_does_not_overwrite_existing_artifact(tmp_path):
    dataset = tmp_path / "sample.csv"
    artifacts = tmp_path / "models"
    _write_classification_csv(dataset)
    artifacts.mkdir()
    (artifacts / "ml-smoke-001.joblib").write_text("preserve", encoding="utf-8")
    engine = SklearnMLEngine()

    with pytest.raises(FileExistsError, match="ya existe"):
        engine.train(_request(dataset, artifacts))



def test_ml_engine_supports_regression_metrics(tmp_path):
    dataset = tmp_path / "regression.csv"
    with dataset.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["input", "target"])
        for index in range(50):
            writer.writerow([index, 3.5 * index + 2.0])

    request = TrainingRequest(
        "regression-smoke-001",
        "ml",
        config={
            "task": "regression",
            "estimator": "ridge",
            "dataset_path": str(dataset),
            "target_column": "target",
            "artifact_dir": str(tmp_path / "regression-models"),
            "random_state": 11,
        },
        approved=True,
    )
    registry = TrainingEngineRegistry()
    registry.register(SklearnMLEngine())

    result = registry.run(request)

    assert result.status == "completed"
    assert set(result.metrics) == {"mae", "rmse", "r2"}
    assert result.metrics["rmse"] >= 0
    assert result.artifacts[0].endswith("regression-smoke-001.joblib")
