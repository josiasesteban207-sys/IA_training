import json
import random

import pytest

from core.datasets.provenance import build_dataset_manifest, save_dataset_manifest
from core.evaluation.gates import evaluate_candidate
from core.experiments.lineage import ExperimentLineageStore
from core.models.artifact_registry import ArtifactRegistry
from core.runtime.reproducibility import apply_reproducibility, environment_fingerprint


def test_dataset_manifest_is_deterministic_and_uses_relative_paths(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "cat").mkdir(parents=True)
    (dataset / "cat" / "a.txt").write_text("alpha", encoding="utf-8")
    (dataset / "cat" / "b.txt").write_text("beta", encoding="utf-8")
    first = build_dataset_manifest(dataset)
    second = build_dataset_manifest(dataset)
    assert first["dataset_id"] == second["dataset_id"]
    assert first["file_count"] == 2
    assert all(not item["path"].startswith(str(dataset)) for item in first["entries"])
    assert all(len(item["sha256"]) == 64 for item in first["entries"])


def test_manifest_save_refuses_overwrite_by_default(tmp_path):
    path = tmp_path / "manifest.json"
    save_dataset_manifest({"dataset_id": "abc"}, path)
    with pytest.raises(FileExistsError):
        save_dataset_manifest({"dataset_id": "def"}, path)
    assert json.loads(path.read_text(encoding="utf-8"))["dataset_id"] == "abc"


def test_reproducibility_seeds_python_rng_and_reports_environment():
    report = apply_reproducibility(1234)
    first = random.random()
    apply_reproducibility(1234)
    assert random.random() == first
    assert report["seed"] == 1234
    assert report["cross_hardware_bitwise_guarantee"] is False
    assert "versions" in environment_fingerprint()


def test_artifact_registry_requires_approval_and_detects_mutation(tmp_path):
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"model-v1")
    registry = ArtifactRegistry(tmp_path / "registry")
    record = registry.register(artifact, experiment_id="exp-1", model_family="dl", metrics={"accuracy": 0.9})
    with pytest.raises(PermissionError):
        registry.promote(record["artifact_id"])
    artifact.write_bytes(b"model-v2")
    with pytest.raises(ValueError, match="cambió"):
        registry.promote(record["artifact_id"], approved=True)
    assert not registry.current_path.exists()


def test_artifact_registry_promotes_only_after_explicit_approval(tmp_path):
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"model-v1")
    registry = ArtifactRegistry(tmp_path / "registry")
    record = registry.register(artifact, experiment_id="exp-1", model_family="dl")
    promotion = registry.promote(record["artifact_id"], approved=True)
    assert promotion["approval"] == "explicit_user_approval"
    assert json.loads(registry.current_path.read_text(encoding="utf-8"))["artifact_id"] == record["artifact_id"]
    assert len(registry.promotions_path.read_text(encoding="utf-8").splitlines()) == 1


def test_evaluation_gate_requires_threshold_and_baseline_improvement():
    policy = {"accuracy": {"direction": "max", "threshold": 0.9, "min_improvement": 0.02}}
    result = evaluate_candidate({"accuracy": 0.93}, policy, baseline_metrics={"accuracy": 0.90})
    assert result["passed"] is True
    assert result["requires_human_approval"] is True
    assert result["promotion_performed"] is False
    rejected = evaluate_candidate({"accuracy": 0.91}, policy, baseline_metrics={"accuracy": 0.90})
    assert rejected["passed"] is False


def test_evaluation_gate_fails_closed_for_missing_metric():
    result = evaluate_candidate({}, {"f1": {"direction": "max", "threshold": 0.8}})
    assert result["passed"] is False


def test_lineage_tracks_ancestors_and_rejects_cycles(tmp_path):
    store = ExperimentLineageStore(tmp_path / "lineage.jsonl")
    store.add("exp-a", "exp-b")
    store.add("exp-b", "exp-c")
    assert store.ancestors("exp-c") == ("exp-a", "exp-b")
    with pytest.raises(ValueError, match="ciclo"):
        store.add("exp-c", "exp-a")
    with pytest.raises(ValueError, match="ya existe"):
        store.add("exp-a", "exp-b")
