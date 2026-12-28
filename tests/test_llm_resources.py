import json

import pytest

from core.llm.resource_planner import build_llm_resource_plan
from core.llm.budget import enforce_llm_resource_limits
from core.runtime.execution import ResourceLimits


def _model(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "tiny", "hidden_size": 64, "num_hidden_layers": 2,
    }), encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"x" * 2048)
    return model


def _config(tmp_path):
    return {
        "artifact_dir": str(tmp_path / "artifacts" / "adapter"),
        "max_length": 128, "batch_size": 1,
        "target_modules": ["q_proj", "v_proj"],
    }


def test_llm_preflight_reports_ready_with_caution_and_does_not_train(tmp_path):
    plan = build_llm_resource_plan(
        _model(tmp_path), _config(tmp_path), device="cuda",
        ram_available_bytes=8 * 1024**3,
        cuda_memory=(7 * 1024**3, 8 * 1024**3),
        storage_free_bytes=20 * 1024**3, storage_reserve_bytes=1,
    )
    assert plan["status"] == "ready_with_caution"
    assert plan["training_started"] is False
    assert plan["automatic_changes"] is False
    assert plan["estimated_peak_memory_bytes"] > 0


def test_llm_preflight_blocks_insufficient_gpu_memory(tmp_path):
    plan = build_llm_resource_plan(
        _model(tmp_path), _config(tmp_path), device="cuda",
        ram_available_bytes=8 * 1024**3,
        cuda_memory=(256 * 1024, 8 * 1024**3),
        storage_free_bytes=20 * 1024**3, storage_reserve_bytes=1,
    )
    assert plan["status"] == "blocked"
    with pytest.raises(MemoryError):
        enforce_llm_resource_limits(plan, ResourceLimits())


def test_llm_preflight_requires_review_when_architecture_metadata_missing(tmp_path):
    model = _model(tmp_path)
    (model / "config.json").write_text(json.dumps({"model_type": "unknown"}), encoding="utf-8")
    plan = build_llm_resource_plan(
        model, _config(tmp_path), device="cpu",
        ram_available_bytes=8 * 1024**3, storage_free_bytes=20 * 1024**3,
        storage_reserve_bytes=1,
    )
    assert plan["status"] == "review_required"
    assert plan["estimated_peak_memory_bytes"] is None


def test_llm_budget_rejects_memory_limit_overrun(tmp_path):
    config = _config(tmp_path)
    config["max_length"] = 4096
    plan = build_llm_resource_plan(
        _model(tmp_path), config, device="cuda",
        ram_available_bytes=8 * 1024**3,
        cuda_memory=(7 * 1024**3, 8 * 1024**3),
        storage_free_bytes=20 * 1024**3, storage_reserve_bytes=1,
    )
    with pytest.raises(MemoryError):
        enforce_llm_resource_limits(plan, ResourceLimits(max_memory_mb=1))


def test_llm_budget_rejects_gpu_when_target_disallows_it(tmp_path):
    plan = build_llm_resource_plan(
        _model(tmp_path), _config(tmp_path), device="cuda",
        ram_available_bytes=8 * 1024**3,
        cuda_memory=(7 * 1024**3, 8 * 1024**3),
        storage_free_bytes=20 * 1024**3, storage_reserve_bytes=1,
    )
    with pytest.raises(PermissionError, match="no permite usar GPU"):
        enforce_llm_resource_limits(plan, ResourceLimits(max_gpu_count=0), device="cuda")


def test_llm_preflight_blocks_insufficient_artifact_storage(tmp_path):
    plan = build_llm_resource_plan(
        _model(tmp_path), _config(tmp_path), device="cpu",
        ram_available_bytes=8 * 1024**3,
        storage_free_bytes=16 * 1024**2, storage_reserve_bytes=1,
    )
    assert plan["status"] == "blocked"
    with pytest.raises(OSError, match="artefacto"):
        enforce_llm_resource_limits(plan, ResourceLimits())


def test_llm_budget_rejects_unimplemented_wall_clock_limit(tmp_path):
    plan = build_llm_resource_plan(
        _model(tmp_path), _config(tmp_path), device="cpu",
        ram_available_bytes=8 * 1024**3,
        storage_free_bytes=20 * 1024**3, storage_reserve_bytes=1,
    )
    with pytest.raises(NotImplementedError, match="límite de tiempo"):
        enforce_llm_resource_limits(plan, ResourceLimits(max_runtime_seconds=60))
