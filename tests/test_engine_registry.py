import pytest

from core.engines import TrainingEngineRegistry, TrainingRequest, TrainingResult
from core.runtime.execution import ExecutionTarget


class DummyEngine:
    family = "ml"

    def __init__(self):
        self.validated = False
        self.trained = False

    def validate(self, request):
        self.validated = True

    def train(self, request):
        self.trained = True
        return TrainingResult(
            experiment_id=request.experiment_id,
            model_family="ml",
            status="completed",
            metrics={"accuracy": 0.95},
            artifacts=("models/ml/candidate.pkl",),
        )


def test_registry_exposes_registered_families():
    registry = TrainingEngineRegistry()
    registry.register(DummyEngine())
    assert registry.available_families() == ("ml",)


def test_training_is_blocked_without_explicit_approval():
    engine = DummyEngine()
    registry = TrainingEngineRegistry()
    registry.register(engine)
    request = TrainingRequest("exp-001", "ml")

    with pytest.raises(PermissionError, match="aprobar"):
        registry.run(request)

    assert not engine.validated
    assert not engine.trained


def test_remote_training_requires_explicit_data_transfer_authorization():
    engine = DummyEngine()
    registry = TrainingEngineRegistry()
    registry.register(engine)
    request = TrainingRequest(
        "exp-002",
        "ml",
        target=ExecutionTarget(mode="remote", remote_profile="lab-gpu"),
        approved=True,
    )

    with pytest.raises(PermissionError, match="transferir datos"):
        registry.run(request)

    assert not engine.trained


def test_approved_local_training_uses_normalized_result():
    engine = DummyEngine()
    registry = TrainingEngineRegistry()
    registry.register(engine)
    request = TrainingRequest("exp-003", "ml", approved=True)

    result = registry.run(request)

    assert engine.validated and engine.trained
    assert result.status == "completed"
    assert result.metrics["accuracy"] == 0.95


def test_duplicate_engine_registration_is_rejected():
    registry = TrainingEngineRegistry()
    registry.register(DummyEngine())
    with pytest.raises(ValueError, match="Ya existe"):
        registry.register(DummyEngine())


def test_result_rejects_non_numeric_metrics():
    with pytest.raises(TypeError, match="numéricas"):
        TrainingResult("exp-004", "ml", "completed", metrics={"accuracy": "high"})
