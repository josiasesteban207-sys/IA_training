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


def test_ml_engine_trains_bounded_mlp_classifier(tmp_path):
    dataset = tmp_path / "mlp-classification.csv"
    artifacts = tmp_path / "mlp-models"
    _write_classification_csv(dataset)
    request = _request(
        dataset,
        artifacts,
        estimator="mlp",
        hidden_layer_sizes=(8, 4),
        max_iter=120,
        early_stopping=False,
        max_parameters=2_000,
    )

    result = TrainingEngineRegistry()
    result.register(SklearnMLEngine())
    trained = result.run(request)

    assert trained.status == "completed"
    assert trained.metadata["estimator"] == "mlp"
    assert trained.metadata["hidden_layer_sizes"] == [8, 4]
    assert trained.metadata["max_parameters"] == 2_000
    assert trained.metadata["iterations_run"] > 0
    assert isinstance(trained.metadata["convergence_warnings"], list)
    assert (artifacts / "ml-smoke-001.joblib").is_file()


def test_ml_engine_rejects_mlp_architecture_over_parameter_budget(tmp_path):
    dataset = tmp_path / "mlp-budget.csv"
    _write_classification_csv(dataset)
    request = _request(
        dataset,
        tmp_path / "models",
        estimator="mlp",
        hidden_layer_sizes=(256, 128),
        max_parameters=100,
    )

    with pytest.raises(ValueError, match="supera"):
        SklearnMLEngine().validate(request)


def test_ml_engine_rejects_invalid_mlp_hidden_layers(tmp_path):
    dataset = tmp_path / "mlp-invalid.csv"
    _write_classification_csv(dataset)
    request = _request(
        dataset,
        tmp_path / "models",
        estimator="mlp",
        hidden_layer_sizes=(16, True),
    )

    with pytest.raises(ValueError, match="unidades"):
        SklearnMLEngine().validate(request)


def test_ml_engine_trains_bounded_mlp_regressor(tmp_path):
    dataset = tmp_path / "mlp-regression.csv"
    with dataset.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["input", "target"])
        for index in range(80):
            writer.writerow([index, 2.0 * index + 1.0])

    request = TrainingRequest(
        "mlp-regression-smoke",
        "ml",
        config={
            "task": "regression",
            "estimator": "mlp",
            "dataset_path": str(dataset),
            "target_column": "target",
            "artifact_dir": str(tmp_path / "mlp-regression-models"),
            "hidden_layer_sizes": (8,),
            "max_iter": 120,
            "early_stopping": False,
            "random_state": 13,
        },
        approved=True,
    )
    registry = TrainingEngineRegistry()
    registry.register(SklearnMLEngine())

    result = registry.run(request)

    assert result.status == "completed"
    assert result.metadata["estimator"] == "mlp"
    assert result.metadata["iterations_run"] > 0
    assert result.metadata["loss"] >= 0
    assert isinstance(result.metadata["convergence_warnings"], list)
    assert set(result.metrics) == {"mae", "rmse", "r2"}
