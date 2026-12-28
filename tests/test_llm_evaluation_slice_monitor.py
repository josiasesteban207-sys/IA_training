import pytest

from core.llm.evaluation_slice_monitor import (
    build_evaluation_slice_snapshot,
    monitor_evaluation_slice_trends,
)


def _snapshot(run_id, a, b, *, counts=None, evaluator="judge-v1"):
    return {
        "schema": "llm_evaluation_slice_snapshot_v1",
        "run_id": run_id,
        "evaluator_id": evaluator,
        "group_sample_counts": counts or {"A": 12, "B": 12},
        "dimensions": {"quality": {"A": a, "B": b}},
        "content_retained": False,
        "personal_data_retained": False,
    }


def _report(a, b):
    return {
        "schema": "llm_evaluation_slices_v1",
        "group_sample_counts": {"A": 8, "B": 9},
        "dimensions": {"quality": {"group_means": {"A": a, "B": b}}},
    }


def test_builds_compact_snapshot_without_content():
    snapshot = build_evaluation_slice_snapshot(
        _report(0.8, 0.7), run_id="run-001", evaluator_id="judge-v1"
    )
    assert snapshot["schema"] == "llm_evaluation_slice_snapshot_v1"
    assert snapshot["dimensions"]["quality"] == {"A": 0.8, "B": 0.7}
    assert snapshot["group_sample_counts"] == {"A": 8, "B": 9}
    assert snapshot["content_retained"] is False
    assert snapshot["personal_data_retained"] is False


def test_detects_group_score_drift_across_runs():
    report = monitor_evaluation_slice_trends([
        _snapshot("run-1", 0.90, 0.88),
        _snapshot("run-2", 0.86, 0.87),
        _snapshot("run-3", 0.75, 0.86),
    ])
    assert report["overall_status"] == "drift_signal"
    assert report["dimensions"]["quality"]["groups"]["A"]["status"] == "drift_signal"
    assert "group_shift:quality:A" in report["alert_codes"]


def test_detects_growth_in_maximum_group_gap():
    report = monitor_evaluation_slice_trends([
        _snapshot("run-1", 0.80, 0.78),
        _snapshot("run-2", 0.84, 0.72),
        _snapshot("run-3", 0.88, 0.65),
    ])
    assert report["dimensions"]["quality"]["disparity_status"] == "disparity_growth_signal"
    assert report["overall_status"] == "drift_signal"


def test_reports_watch_for_intermediate_spike_that_returns_to_baseline():
    report = monitor_evaluation_slice_trends([
        _snapshot("run-1", 0.80, 0.78),
        _snapshot("run-2", 0.68, 0.78),
        _snapshot("run-3", 0.80, 0.78),
    ])
    assert report["overall_status"] == "watch"
    assert report["dimensions"]["quality"]["groups"]["A"]["status"] == "watch"


def test_stable_when_changes_stay_within_limits():
    report = monitor_evaluation_slice_trends([
        _snapshot("run-1", 0.80, 0.78),
        _snapshot("run-2", 0.81, 0.79),
        _snapshot("run-3", 0.805, 0.775),
    ])
    assert report["overall_status"] == "stable"
    assert report["alert_codes"] == []


def test_insufficient_evidence_for_too_few_runs():
    report = monitor_evaluation_slice_trends([
        _snapshot("run-1", 0.9, 0.8),
        _snapshot("run-2", 0.7, 0.8),
    ])
    assert report["overall_status"] == "insufficient_evidence"


def test_insufficient_evidence_for_small_groups():
    report = monitor_evaluation_slice_trends([
        _snapshot("run-1", 0.9, 0.8, counts={"A": 2, "B": 12}),
        _snapshot("run-2", 0.8, 0.8, counts={"A": 2, "B": 12}),
        _snapshot("run-3", 0.7, 0.8, counts={"A": 2, "B": 12}),
    ])
    assert report["sample_adequate"] is False
    assert report["overall_status"] == "insufficient_evidence"


def test_rejects_mixed_evaluators():
    with pytest.raises(ValueError, match="mismo evaluador"):
        monitor_evaluation_slice_trends([
            _snapshot("run-1", 0.8, 0.7, evaluator="judge-a"),
            _snapshot("run-2", 0.8, 0.7, evaluator="judge-b"),
            _snapshot("run-3", 0.8, 0.7, evaluator="judge-a"),
        ])


def test_rejects_duplicate_run_ids():
    with pytest.raises(ValueError, match="duplicado"):
        monitor_evaluation_slice_trends([
            _snapshot("run-1", 0.8, 0.7),
            _snapshot("run-1", 0.8, 0.7),
            _snapshot("run-3", 0.8, 0.7),
        ])


def test_rejects_changed_group_or_dimension_schema():
    second = _snapshot("run-2", 0.8, 0.7)
    second["dimensions"] = {"grounding": {"A": 0.8, "B": 0.7}}
    with pytest.raises(ValueError, match="grupos y dimensiones"):
        monitor_evaluation_slice_trends([
            _snapshot("run-1", 0.8, 0.7),
            second,
            _snapshot("run-3", 0.8, 0.7),
        ])


def test_rejects_invalid_means_and_counts():
    invalid = _snapshot("run-2", 0.8, 0.7)
    invalid["dimensions"]["quality"]["A"] = float("nan")
    with pytest.raises(ValueError, match="finito"):
        monitor_evaluation_slice_trends([
            _snapshot("run-1", 0.8, 0.7), invalid,
            _snapshot("run-3", 0.8, 0.7),
        ])


def test_snapshot_builder_rejects_uncontrolled_identifiers():
    with pytest.raises(ValueError, match="run_id"):
        build_evaluation_slice_snapshot(_report(0.8, 0.7), run_id="bad id", evaluator_id="judge")


def test_monitor_output_requires_human_review_and_retains_no_content():
    report = monitor_evaluation_slice_trends([
        _snapshot("run-1", 0.8, 0.7),
        _snapshot("run-2", 0.8, 0.7),
        _snapshot("run-3", 0.8, 0.7),
    ])
    assert report["human_review_required"] is True
    assert report["automated_decision"] is False
    assert report["raw_prompts_or_responses_retained"] is False
    assert report["personal_data_retained"] is False


@pytest.mark.parametrize("limit", [True, float("nan"), -0.1, 1.1, "0.1"])
def test_rejects_invalid_shift_thresholds(limit):
    rows = [
        _snapshot("run-1", 0.8, 0.7),
        _snapshot("run-2", 0.8, 0.7),
        _snapshot("run-3", 0.8, 0.7),
    ]
    with pytest.raises(ValueError):
        monitor_evaluation_slice_trends(rows, maximum_group_mean_shift=limit)


def test_rejects_invalid_minimum_run_count():
    with pytest.raises(ValueError, match="minimum_runs"):
        monitor_evaluation_slice_trends([
            _snapshot("run-1", 0.8, 0.7),
            _snapshot("run-2", 0.8, 0.7),
        ], minimum_runs=1)


def test_rejects_snapshot_with_fewer_than_two_groups():
    snapshot = _snapshot("run-2", 0.8, 0.7)
    snapshot["group_sample_counts"] = {"A": 12}
    snapshot["dimensions"]["quality"] = {"A": 0.8}
    with pytest.raises(ValueError, match="dos grupos"):
        monitor_evaluation_slice_trends([
            _snapshot("run-1", 0.8, 0.7),
            snapshot,
            _snapshot("run-3", 0.8, 0.7),
        ])


def test_rejects_group_counts_that_do_not_match_dimension_means():
    snapshot = _snapshot("run-2", 0.8, 0.7)
    snapshot["group_sample_counts"] = {"A": 12, "C": 12}
    with pytest.raises(ValueError, match="Medias por grupo incompletas"):
        monitor_evaluation_slice_trends([
            _snapshot("run-1", 0.8, 0.7),
            snapshot,
            _snapshot("run-3", 0.8, 0.7),
        ])
