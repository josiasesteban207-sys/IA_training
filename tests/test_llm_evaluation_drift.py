import pytest

from core.llm.evaluation_drift import (
    analyze_temporal_score_drift,
    build_evaluation_drift_report,
    build_score_distribution_profile,
    compare_score_distributions,
)


def _rows(values, dimension="quality", prefix="case"):
    return [
        {"case_id": f"{prefix}-{index}", "scores": {dimension: value}}
        for index, value in enumerate(values)
    ]


def _multi_rows(quality, safety, prefix="case"):
    return [
        {
            "case_id": f"{prefix}-{index}",
            "scores": {"quality": quality[index], "safety": safety[index]},
        }
        for index in range(len(quality))
    ]


def test_profile_builds_normalized_histograms_without_case_ids():
    report = build_score_distribution_profile(_rows([0.0, 0.1, 0.9, 1.0]), bin_count=2)
    dimension = report["dimensions"]["quality"]
    assert report["sample_count"] == 4
    assert dimension["bin_counts"] == [2, 2]
    assert sum(dimension["bin_probabilities"]) == pytest.approx(1.0)
    assert dimension["mean_score"] == pytest.approx(0.5)
    assert report["case_ids_retained"] is False


def test_profile_handles_multiple_dimensions():
    report = build_score_distribution_profile(_multi_rows([0.2, 0.8], [0.4, 0.6]))
    assert set(report["dimensions"]) == {"quality", "safety"}
    assert report["dimension_count"] == 2


@pytest.mark.parametrize("records, message", [
    ([], "no vacía"),
    ([None], "mapping"),
    ([{"case_id": "bad id", "scores": {"quality": 0.5}}], "case_id"),
    ([{"case_id": "a", "scores": {"quality": 0.5}}, {"case_id": "a", "scores": {"quality": 0.6}}], "únicos"),
    ([{"case_id": "a", "scores": {}}], "no vacío"),
])
def test_profile_rejects_invalid_records(records, message):
    with pytest.raises((ValueError, TypeError), match=message):
        build_score_distribution_profile(records)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_profile_rejects_invalid_score_values(value):
    with pytest.raises(ValueError, match="scores.quality"):
        build_score_distribution_profile(_rows([value]))


def test_profile_rejects_invalid_configuration():
    rows = _rows([0.2, 0.8])
    with pytest.raises(ValueError, match="bin_count"):
        build_score_distribution_profile(rows, bin_count=1)
    with pytest.raises(ValueError, match="smoothing"):
        build_score_distribution_profile(rows, smoothing=0)


def test_distribution_comparison_is_stable_for_identical_samples():
    rows = _rows([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    report = compare_score_distributions(rows, rows, minimum_cases=6, bin_count=3)
    assert report["status"] == "within_thresholds"
    assert report["dimensions"]["quality"]["psi"] == pytest.approx(0.0)
    assert report["dimensions"]["quality"]["jensen_shannon_divergence"] == pytest.approx(0.0)


def test_distribution_comparison_detects_large_shift():
    reference = _rows([0.05] * 40, prefix="old")
    current = _rows([0.95] * 40, prefix="new")
    report = compare_score_distributions(
        reference, current, minimum_cases=30, bin_count=5,
        psi_threshold=0.2, js_threshold=0.1,
    )
    assert report["status"] == "distribution_shift"
    assert report["shifted_dimensions"] == ["quality"]
    assert report["dimensions"]["quality"]["mean_delta"] > 0.8
    assert report["human_review_required"] is True


def test_distribution_comparison_reports_insufficient_evidence():
    report = compare_score_distributions(
        _rows([0.1, 0.2]), _rows([0.8, 0.9], prefix="new"),
        minimum_cases=10,
    )
    assert report["status"] == "insufficient_evidence"
    assert report["sample_adequate"] is False


def test_distribution_comparison_preserves_signal_with_insufficient_sample():
    reference = _rows([0.05, 0.05], prefix="old")
    current = _rows([0.95, 0.95], prefix="new")
    report = compare_score_distributions(
        reference, current, minimum_cases=30, bin_count=5,
    )
    assert report["sample_adequate"] is False
    assert report["status"] == "insufficient_evidence"
    assert report["shift_detected"] is True
    assert report["signal_status"] == "distribution_shift"
    assert report["shifted_dimensions"] == ["quality"]


def test_consolidated_report_prioritizes_current_signal_with_insufficient_sample():
    report = build_evaluation_drift_report(
        _rows([0.05, 0.05], prefix="old"),
        _rows([0.95, 0.95], prefix="new"),
        minimum_cases=30, bin_count=5,
    )
    assert report["distribution_comparison"]["sample_adequate"] is False
    assert report["distribution_comparison"]["status"] == "insufficient_evidence"
    assert report["distribution_comparison"]["shift_detected"] is True
    assert report["overall_status"] == "review_required"


def test_distribution_comparison_preserves_signal_when_another_dimension_is_stable():
    reference = _multi_rows([0.1] * 40, [0.5] * 40, prefix="old")
    current = _multi_rows([0.9] * 40, [0.5] * 40, prefix="new")
    report = compare_score_distributions(reference, current, minimum_cases=30, bin_count=5)
    assert report["status"] == "distribution_shift"
    assert report["shifted_dimensions"] == ["quality"]
    assert report["dimensions"]["safety"]["status"] == "within_thresholds"


def test_distribution_comparison_requires_same_dimensions():
    with pytest.raises(ValueError, match="mismas dimensiones"):
        compare_score_distributions(_rows([0.2]), _rows([0.2], "helpfulness", "new"))


def test_distribution_comparison_rejects_invalid_thresholds():
    rows = _rows([0.2, 0.8])
    with pytest.raises(ValueError, match="minimum_cases"):
        compare_score_distributions(rows, rows, minimum_cases=1)
    with pytest.raises(ValueError, match="psi_threshold"):
        compare_score_distributions(rows, rows, psi_threshold=0)
    with pytest.raises(ValueError, match="js_threshold"):
        compare_score_distributions(rows, rows, js_threshold=1.1)


def test_temporal_analysis_detects_persistent_shift_against_first_window():
    windows = [
        {"window_id": "baseline", "records": _rows([0.1] * 40, prefix="b")},
        {"window_id": "week-1", "records": _rows([0.9] * 40, prefix="w1")},
        {"window_id": "week-2", "records": _rows([0.95] * 40, prefix="w2")},
    ]
    report = analyze_temporal_score_drift(windows, minimum_cases=30, bin_count=5)
    assert report["status"] == "persistent_distribution_shift"
    assert report["latest_shift_streak"] == 2
    assert report["persistent_shift"] is True


def test_temporal_analysis_distinguishes_single_window_shift():
    windows = [
        {"window_id": "baseline", "records": _rows([0.1] * 40, prefix="b")},
        {"window_id": "week-1", "records": _rows([0.9] * 40, prefix="w1")},
        {"window_id": "week-2", "records": _rows([0.1] * 40, prefix="w2")},
    ]
    report = analyze_temporal_score_drift(windows, minimum_cases=30, bin_count=5)
    assert report["status"] == "distribution_shift_detected"
    assert report["persistent_shift"] is False
    assert report["latest_shift_streak"] == 0


def test_temporal_analysis_keeps_insufficient_evidence_visible():
    windows = [
        {"window_id": "baseline", "records": _rows([0.1, 0.2], prefix="b")},
        {"window_id": "later", "records": _rows([0.8, 0.9], prefix="l")},
    ]
    report = analyze_temporal_score_drift(windows, minimum_cases=10)
    assert report["status"] == "insufficient_evidence"
    assert report["shift_detected"] is True
    assert report["comparisons"][0]["sample_adequate"] is False


def test_temporal_analysis_rejects_duplicate_window_ids_and_bad_count():
    windows = [
        {"window_id": "same", "records": _rows([0.1, 0.2])},
        {"window_id": "same", "records": _rows([0.8, 0.9], prefix="new")},
    ]
    with pytest.raises(ValueError, match="window_id"):
        analyze_temporal_score_drift(windows)
    with pytest.raises(ValueError, match="dos ventanas"):
        analyze_temporal_score_drift(windows[:1])


def test_temporal_analysis_rejects_invalid_persistence_setting():
    windows = [
        {"window_id": "a", "records": _rows([0.1, 0.2])},
        {"window_id": "b", "records": _rows([0.8, 0.9], prefix="new")},
    ]
    with pytest.raises(ValueError, match="persistence_windows"):
        analyze_temporal_score_drift(windows, persistence_windows=0)


def test_consolidated_report_requires_review_for_current_shift():
    report = build_evaluation_drift_report(
        _rows([0.05] * 40, prefix="old"),
        _rows([0.95] * 40, prefix="new"),
        minimum_cases=30, bin_count=5,
    )
    assert report["overall_status"] == "review_required"
    assert report["cause_established"] is False
    assert report["model_modified"] is False


def test_consolidated_report_prioritizes_temporal_signal_over_insufficient_current_sample():
    windows = [
        {"window_id": "base", "records": _rows([0.05] * 40, prefix="base")},
        {"window_id": "one", "records": _rows([0.95] * 40, prefix="one")},
        {"window_id": "two", "records": _rows([0.95] * 40, prefix="two")},
    ]
    report = build_evaluation_drift_report(
        _rows([0.1, 0.2], prefix="small-old"),
        _rows([0.8, 0.9], prefix="small-new"),
        temporal_windows=windows, minimum_cases=30, bin_count=5,
    )
    assert report["distribution_comparison"]["status"] == "insufficient_evidence"
    assert report["distribution_comparison"]["shift_detected"] is True
    assert report["temporal_analysis"]["status"] == "persistent_distribution_shift"
    assert report["temporal_analysis"]["shift_detected"] is True
    assert report["overall_status"] == "review_required"


def test_consolidated_report_marks_insufficient_without_signals():
    report = build_evaluation_drift_report(
        _rows([0.1, 0.2], prefix="old"),
        _rows([0.1, 0.2], prefix="new"),
        minimum_cases=10,
    )
    assert report["overall_status"] == "insufficient_evidence"
    assert report["automated_decision"] is False
    assert report["deployment_performed"] is False
