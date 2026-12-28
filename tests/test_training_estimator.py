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
