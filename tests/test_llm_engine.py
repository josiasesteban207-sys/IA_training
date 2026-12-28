import json

import pytest

from core.engines.contracts import TrainingRequest
from core.engines.llm import LocalLLMSFTEngine


def _request(tmp_path, **overrides):
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}", encoding="utf-8")
    dataset = tmp_path / "chat.jsonl"
    dataset.write_text(json.dumps({"messages": [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Buenas"},
    ]}) + "\n", encoding="utf-8")
    config = {
        "model_dir": str(model),
        "dataset_path": str(dataset),
        "artifact_dir": str(tmp_path / "adapter"),
        "target_modules": ["q_proj", "v_proj"],
    }
    config.update(overrides)
    return TrainingRequest(
        experiment_id="llm-test", model_family="llm",
        config=config, approved=True,
    )


def test_llm_engine_validates_explicit_local_inputs(tmp_path):
    engine = LocalLLMSFTEngine()
    request = _request(tmp_path)
    engine.validate(request)


def test_llm_engine_rejects_existing_artifact(tmp_path):
    destination = tmp_path / "adapter"
    destination.mkdir()
    engine = LocalLLMSFTEngine()
    with pytest.raises(FileExistsError):
        engine.validate(_request(tmp_path, artifact_dir=str(destination)))


def test_llm_engine_rejects_remote_execution(tmp_path):
    from core.runtime.execution import ExecutionTarget
    request = _request(tmp_path)
    remote = TrainingRequest(
        experiment_id=request.experiment_id, model_family="llm",
        config=request.config, target=ExecutionTarget(mode="remote", remote_profile="test-runner"), approved=True,
        data_transfer_authorized=True,
    )
    with pytest.raises(NotImplementedError):
        LocalLLMSFTEngine().validate(remote)


def test_llm_engine_requires_approval_before_training(tmp_path):
    request = _request(tmp_path)
    unapproved = TrainingRequest(
        experiment_id=request.experiment_id, model_family="llm",
        config=request.config, approved=False,
    )
    with pytest.raises(PermissionError):
        LocalLLMSFTEngine().train(unapproved)
