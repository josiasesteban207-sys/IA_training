import pytest
from core.planning.training_estimator import TrainingRequest, estimate_training
from core.planning.forecast_report import build_forecast_report


def test_steps_and_storage_are_calculated():
    forecast = estimate_training(TrainingRequest(samples=101, epochs=3, batch_size=16, dataset_bytes=1000, checkpoint_bytes=500, checkpoint_count=2))
    assert forecast.steps_per_epoch == 7
    assert forecast.total_steps == 21
    assert forecast.estimated_storage_bytes == 2000
    assert forecast.estimated_seconds is None
    assert not forecast.time_calibrated


def test_pilot_calibrates_duration_and_scenarios():
    forecast = estimate_training(TrainingRequest(samples=1000, epochs=2, batch_size=100, pilot_seconds=10, pilot_steps=20, safety_factor=1.2))
    assert forecast.time_calibrated
    assert forecast.estimated_seconds == pytest.approx(12.0)
    assert forecast.optimistic_seconds < forecast.estimated_seconds < forecast.conservative_seconds
    assert forecast.confidence == "medium"


def test_invalid_request_is_rejected():
    with pytest.raises(ValueError):
        TrainingRequest(samples=0, epochs=1, batch_size=1)


def test_report_contains_chart_ready_data():
    forecast = estimate_training(TrainingRequest(samples=100, epochs=1, batch_size=10, measured_steps_per_second=2))
    report = build_forecast_report(forecast, {"gpu": [{"total_bytes": 1000, "free_bytes": 400}], "ram_total_bytes": 2000, "ram_used_bytes": 500}, {"total_bytes": 12000, "used_bytes": 3000, "free_bytes": 9000})
    assert len(report["charts"]["resource_usage"]) == 3
    assert len(report["charts"]["duration_scenarios"]) == 3



def test_calibration_store_uses_matching_signatures_and_median(tmp_path):
    from core.planning.calibration import CalibrationRecord, CalibrationSignature, CalibrationStore

    store = CalibrationStore(tmp_path / "telemetry" / "runs.jsonl")
    signature = CalibrationSignature("dl", "cnn", "cuda:0", "float16", 64, 16, 0)
    other = CalibrationSignature("dl", "cnn", "cpu", "float32", 64, 16, 0)
    for index, throughput in enumerate((2.0, 4.0, 100.0)):
        store.append(CalibrationRecord.create(signature, f"run-{index}", 100, 100 / throughput))
    store.append(CalibrationRecord.create(other, "cpu-run", 100, 1.0))

    median, count = store.median_throughput(signature)

    assert median == pytest.approx(4.0)
    assert count == 3


def test_calibration_store_requires_three_matching_runs(tmp_path):
    from core.planning.calibration import CalibrationRecord, CalibrationSignature, CalibrationStore

    store = CalibrationStore(tmp_path / "runs.jsonl")
    signature = CalibrationSignature("dl", "cnn", "cpu", "float32", 32, 8, 0)
    store.append(CalibrationRecord.create(signature, "one", 10, 2.0))

    median, count = store.median_throughput(signature)

    assert median is None
    assert count == 1


def test_calibration_store_ignores_malformed_lines(tmp_path):
    from core.planning.calibration import CalibrationRecord, CalibrationSignature, CalibrationStore

    path = tmp_path / "runs.jsonl"
    store = CalibrationStore(path)
    signature = CalibrationSignature("dl", "cnn", "cpu", "float32", 32, 8, 0)
    store.append(CalibrationRecord.create(signature, "one", 10, 2.0))
    with path.open("a", encoding="utf-8") as stream:
        stream.write("{broken json" + chr(10))

    assert len(store.matching_records(signature)) == 1
