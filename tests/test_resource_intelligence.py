import json
import time

from core.telemetry.resources import ResourceMonitor
from core.telemetry.experiment_store import ExperimentTelemetryStore
from core.planning.resource_analyzer import analyze_resource_usage


def test_resource_monitor_returns_summary_without_assuming_sensor_availability(tmp_path):
    monitor = ResourceMonitor(storage_path=tmp_path, interval_seconds=0.01)
    monitor.start()
    time.sleep(0.04)
    summary = monitor.stop()

    assert summary["sample_count"] >= 2
    assert summary["sampling_interval_seconds"] == 0.01
    assert "process_rss_peak_bytes" in summary
    assert "cuda_peak_allocated_bytes" in summary
    assert summary["storage_free_start_bytes"] is None or summary["storage_free_start_bytes"] > 0


def test_experiment_telemetry_store_is_append_only_and_skips_malformed_lines(tmp_path):
    path = tmp_path / "telemetry" / "runs.jsonl"
    store = ExperimentTelemetryStore(path)
    store.append("exp-1", "dl", {"process_rss_peak_bytes": 1234})
    with path.open("a", encoding="utf-8") as stream:
        stream.write("{invalid" + chr(10))
    store.append("exp-2", "dl", {"process_rss_peak_bytes": 2345})

    records = store.read_all()

    assert [item["experiment_id"] for item in records] == ["exp-1", "exp-2"]
    assert all("dataset_dir" not in item for item in records)
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["schema_version"] == 1


def test_resource_analyzer_marks_unknown_and_detects_estimate_overrun():
    result = analyze_resource_usage(
        {"predicted_peak_ram_bytes": None, "predicted_peak_vram_bytes": 100},
        {"process_rss_peak_bytes": 200, "cuda_peak_allocated_bytes": 150,
         "sample_count": 3, "storage_free_start_bytes": 1000, "storage_free_end_bytes": 900},
    )

    assert result["comparisons"]["ram"]["status"] == "unknown"
    assert result["comparisons"]["vram"]["status"] == "exceeded_estimate"
    assert result["storage_consumption_delta_bytes"] == 100
    assert result["anomalies"]
    assert result["automated_changes"] is False
