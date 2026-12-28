from core.planning.experiment_comparator import compare_experiments
from core.planning.optimizer import propose_training_config
from core.telemetry.dashboard import build_resource_dashboard
from core.telemetry.experiment_store import ExperimentTelemetryStore
from core.telemetry.live_session import LiveResourceSession
import time


def test_historical_comparator_summarizes_only_available_values():
    records = [
        {"model_family": "dl", "resources": {"training_elapsed_seconds": 10, "steps_per_second": 2}},
        {"model_family": "dl", "resources": {"training_elapsed_seconds": 8, "steps_per_second": 3}},
        {"model_family": "ml", "resources": {"training_elapsed_seconds": 1}},
    ]
    result = compare_experiments(records, model_family="dl")
    assert result["experiment_count"] == 2
    assert result["metrics"]["duration_seconds"]["median"] == 9
    assert result["metrics"]["steps_per_second"]["best_observed"] == 3


def test_optimizer_proposes_but_never_applies_changes():
    result = propose_training_config(
        {"batch_size": 16, "precision": "float32"},
        {"cuda_memory_pressure": True, "cuda_peak_allocated_bytes": 5_000_000},
    )
    assert result["proposed_config"]["batch_size"] == 8
    assert result["requires_user_approval"] is True
    assert result["applied"] is False
    assert result["execution_started"] is False


def test_optimizer_does_not_change_config_without_pressure_signal():
    result = propose_training_config({"batch_size": 16}, {"cuda_peak_allocated_bytes": 5_000_000})
    assert result["changes"] == {}
    assert result["requires_user_approval"] is False


def test_live_session_exposes_samples_and_stops(tmp_path):
    session = LiveResourceSession(storage_path=tmp_path, interval_seconds=0.01)
    session.start()
    time.sleep(0.04)
    assert session.latest() is not None
    assert len(session.history()) >= 2
    summary = session.stop()
    assert summary["sample_count"] >= 2


def test_dashboard_builds_read_only_timeline(tmp_path):
    store = ExperimentTelemetryStore(tmp_path / "runs.jsonl")
    store.append("dl-1", "dl", {
        "training_elapsed_seconds": 12,
        "process_cpu_peak_percent": 75,
        "process_rss_peak_bytes": 1000,
        "cuda_peak_allocated_bytes": 2000,
        "storage_consumption_delta_bytes": 500,
    })
    dashboard = build_resource_dashboard(store, model_family="dl")
    assert dashboard["experiment_count"] == 1
    assert dashboard["timeline"][0]["experiment_id"] == "dl-1"
    assert dashboard["timeline"][0]["storage_consumed_bytes"] == 500
    assert dashboard["read_only"] is True


def test_unfiltered_comparator_keeps_model_families_separate():
    records = [
        {"model_family": "dl", "resources": {"training_elapsed_seconds": 10}},
        {"model_family": "ml", "resources": {"training_elapsed_seconds": 1}},
    ]
    result = compare_experiments(records)
    assert result["metrics"] if "metrics" in result else True
    assert result["families"]["dl"]["metrics"]["duration_seconds"]["median"] == 10
    assert result["families"]["ml"]["metrics"]["duration_seconds"]["median"] == 1


def test_storage_delta_is_not_double_counted():
    result = compare_experiments([
        {"model_family": "dl", "resources": {"storage_consumption_delta_bytes": 120}}
    ], model_family="dl")
    assert result["metrics"]["storage_consumed_bytes"]["sample_count"] == 1
