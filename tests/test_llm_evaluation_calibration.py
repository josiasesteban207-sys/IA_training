import pytest

from core.llm.evaluation_calibration import (
    analyze_score_calibration,
    build_calibration_report,
    build_reliability_curve,
    detect_confidence_miscalibration,
)


def _score_rows(predicted, reference=None):
    reference = predicted if reference is None else reference
    return [
        {"case_id": f"case-{index}", "predicted_score": p, "reference_score": r}
        for index, (p, r) in enumerate(zip(predicted, reference))
    ]


def _confidence_rows(confidences, outcomes):
    return [
        {"case_id": f"case-{index}", "confidence": confidence, "outcome": outcome}
        for index, (confidence, outcome) in enumerate(zip(confidences, outcomes))
    ]


def test_score_calibration_reports_mae_rmse_and_signed_bias():
    report = analyze_score_calibration(
        _score_rows([0.8, 0.4, 0.9], [1.0, 0.5, 0.7]),
        minimum_cases=3,
    )
    assert report["sample_count"] == 3
    assert report["mean_absolute_error"] == pytest.approx(1 / 6)
    assert report["root_mean_squared_error"] == pytest.approx((0.03 ** 0.5))
    assert report["mean_signed_error"] == pytest.approx(-0.0333333333)
    assert report["status"] == "score_error_signal"
    assert report["case_content_retained"] is False


def test_score_calibration_marks_small_samples_insufficient():
    report = analyze_score_calibration(_score_rows([0.5, 0.6]))
    assert report["sample_adequate"] is False
    assert report["status"] == "insufficient_evidence"


def test_score_calibration_exact_threshold_is_accepted():
    report = analyze_score_calibration(
        _score_rows([0.6, 0.8], [0.5, 0.7]),
        minimum_cases=2,
        maximum_mean_absolute_error=0.1,
    )
    assert report["mean_absolute_error"] == pytest.approx(0.1)
    assert report["status"] == "within_error_tolerance"


def test_score_calibration_rejects_duplicate_ids_and_bad_scores():
    rows = _score_rows([0.5, 0.6])
    rows[1]["case_id"] = rows[0]["case_id"]
    with pytest.raises(ValueError, match="únicos"):
        analyze_score_calibration(rows)
    rows = _score_rows([0.5, 0.6])
    rows[0]["predicted_score"] = float("nan")
    with pytest.raises(ValueError, match="finito"):
        analyze_score_calibration(rows)


def test_score_calibration_rejects_invalid_configuration():
    rows = _score_rows([0.5, 0.6])
    with pytest.raises(ValueError, match="minimum_cases"):
        analyze_score_calibration(rows, minimum_cases=1)
    with pytest.raises(ValueError, match="maximum_mean_absolute_error"):
        analyze_score_calibration(rows, maximum_mean_absolute_error=1.1)


def test_reliability_curve_is_deterministic_and_includes_confidence_one():
    rows = _confidence_rows(
        [0.05, 0.15, 0.95, 1.0],
        [True, False, True, True],
    )
    report = build_reliability_curve(rows, bin_count=2, minimum_samples=4)
    assert report["status"] == "measured"
    assert report["bins"][0]["sample_count"] == 2
    assert report["bins"][1]["sample_count"] == 2
    assert report["bins"][1]["mean_confidence"] == pytest.approx(0.975)
    assert report["expected_calibration_error"] == pytest.approx(0.2125)
    assert report["raw_content_retained"] is False


def test_reliability_curve_marks_low_sample_size():
    report = build_reliability_curve(
        _confidence_rows([0.8, 0.9], [True, False]),
        minimum_samples=5,
    )
    assert report["sample_adequate"] is False
    assert report["status"] == "insufficient_evidence"


def test_reliability_curve_keeps_empty_bins_without_division_errors():
    report = build_reliability_curve(
        _confidence_rows([0.1, 0.2, 0.3, 0.4], [True, True, False, True]),
        bin_count=4,
        minimum_samples=4,
    )
    assert report["bins"][3]["sample_count"] == 0
    assert report["bins"][3]["mean_confidence"] is None
    assert report["maximum_calibration_error"] >= 0


@pytest.mark.parametrize("outcome", [0, 1, False, True])
def test_reliability_curve_accepts_binary_outcomes(outcome):
    report = build_reliability_curve(
        _confidence_rows([0.5, 0.6], [outcome, outcome]),
        minimum_samples=2,
    )
    assert report["sample_count"] == 2


@pytest.mark.parametrize("outcome", [0.0, 1.0, 2, "true", None])
def test_reliability_curve_rejects_non_binary_outcomes(outcome):
    with pytest.raises(ValueError, match="outcome"):
        build_reliability_curve(_confidence_rows([0.5, 0.6], [outcome, True]))


def test_reliability_curve_rejects_invalid_confidence_and_bin_count():
    rows = _confidence_rows([0.5, 0.6], [True, False])
    rows[0]["confidence"] = 1.2
    with pytest.raises(ValueError, match="confidence"):
        build_reliability_curve(rows)
    rows = _confidence_rows([0.5, 0.6], [True, False])
    with pytest.raises(ValueError, match="bin_count"):
        build_reliability_curve(rows, bin_count=1)


def test_detects_overconfidence_when_confidence_exceeds_observed_accuracy():
    rows = _confidence_rows([0.9] * 10, [True] * 2 + [False] * 8)
    report = detect_confidence_miscalibration(
        rows, bin_count=2, minimum_samples=10, minimum_bin_samples=5,
        overconfidence_tolerance=0.1,
    )
    assert report["status"] == "overconfidence_signal"
    assert report["overconfident_bin_indices"] == [1]
    assert report["automated_decision"] is False


def test_detects_underconfidence_separately():
    rows = _confidence_rows([0.2] * 10, [True] * 9 + [False])
    report = detect_confidence_miscalibration(
        rows, bin_count=2, minimum_samples=10, minimum_bin_samples=5,
    )
    assert report["status"] == "underconfidence_signal"
    assert report["underconfident_bin_indices"] == [0]


def test_miscalibration_requires_enough_samples_per_bin():
    rows = _confidence_rows([0.9] * 10, [False] * 10)
    report = detect_confidence_miscalibration(
        rows, bin_count=4, minimum_samples=10, minimum_bin_samples=11,
    )
    assert report["status"] == "insufficient_evidence"
    assert report["eligible_bin_count"] == 0


def test_miscalibration_exact_tolerance_is_not_flagged():
    rows = _confidence_rows([0.6] * 10, [True] * 5 + [False] * 5)
    report = detect_confidence_miscalibration(
        rows, bin_count=2, minimum_samples=10, minimum_bin_samples=5,
        overconfidence_tolerance=0.1,
    )
    assert report["status"] == "within_tolerance"


def test_consolidated_report_requires_review_for_overconfidence():
    score_rows = _score_rows([0.9] * 10, [0.9] * 10)
    confidence_rows = _confidence_rows([0.9] * 10, [True] * 2 + [False] * 8)
    report = build_calibration_report(
        score_rows, confidence_rows, minimum_score_cases=10,
        minimum_confidence_samples=10, bin_count=2, minimum_bin_samples=5,
    )
    assert report["overall_status"] == "review_required"
    assert report["confidence_calibration"]["status"] == "overconfidence_signal"
    assert report["automated_decision"] is False
    assert report["promotion_performed"] is False


def test_consolidated_report_marks_insufficient_evidence():
    report = build_calibration_report(
        _score_rows([0.5, 0.6]),
        _confidence_rows([0.5, 0.6], [True, False]),
    )
    assert report["overall_status"] == "insufficient_evidence"


def test_consolidated_report_passes_when_both_metrics_are_within_tolerance():
    report = build_calibration_report(
        _score_rows([0.8] * 10, [0.8] * 10),
        _confidence_rows([0.5] * 10, [True] * 5 + [False] * 5),
        minimum_score_cases=10,
        minimum_confidence_samples=10,
        bin_count=2,
        minimum_bin_samples=5,
    )
    assert report["overall_status"] == "within_configured_tolerances"


def test_rejects_non_mapping_records_and_oversized_batches():
    with pytest.raises(TypeError, match="mapping"):
        analyze_score_calibration([None])
    with pytest.raises(ValueError, match="límite"):
        analyze_score_calibration([
            {"case_id": str(index), "predicted_score": 0.5, "reference_score": 0.5}
            for index in range(100_001)
        ])



def test_consolidated_report_preserves_signal_when_other_dataset_is_insufficient():
    report = build_calibration_report(
        _score_rows([0.5, 0.6]),
        _confidence_rows([0.9] * 10, [True] * 2 + [False] * 8),
        minimum_score_cases=10,
        minimum_confidence_samples=10,
        bin_count=2,
        minimum_bin_samples=5,
    )
    assert report["score_calibration"]["status"] == "insufficient_evidence"
    assert report["confidence_calibration"]["status"] == "overconfidence_signal"
    assert report["overall_status"] == "review_required"
