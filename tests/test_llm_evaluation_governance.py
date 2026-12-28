import pytest

from core.llm.evaluation_governance import (
    AdversarialCaseResult,
    build_governance_record,
    calibrate_evaluator,
    detect_group_bias,
    summarize_adversarial_audit,
    verify_governance_record,
)


_DATASET_SHA = "a" * 64


def test_calibration_compares_matched_human_scores():
    report = calibrate_evaluator(
        {"c1": 0.8, "c2": 0.4, "c3": 0.9},
        {"c1": 1.0, "c2": 0.5, "c3": 0.7},
        minimum_cases=3,
    )
    assert report["calibration_status"] == "measured"
    assert report["sample_count"] == 3
    assert report["mean_absolute_error"] == pytest.approx(1 / 6)
    assert report["automated_approval"] is False


def test_calibration_small_sample_requires_review():
    report = calibrate_evaluator({"c1": 0.7, "c2": 0.8}, {"c1": 0.6, "c2": 0.8})
    assert report["calibration_status"] == "review_required"


def test_calibration_rejects_unmatched_cases_and_invalid_scores():
    with pytest.raises(ValueError):
        calibrate_evaluator({"c1": 0.5}, {"c2": 0.5})
    with pytest.raises(ValueError):
        calibrate_evaluator({"c1": 1.2}, {"c1": 0.5})


def test_calibration_exact_minimum_sample_boundary_is_measured():
    report = calibrate_evaluator(
        {"c1": 0.5, "c2": 0.6},
        {"c1": 0.5, "c2": 0.6},
        minimum_cases=2,
    )
    assert report["sample_count"] == report["minimum_cases"] == 2
    assert report["calibration_status"] == "measured"


def test_group_bias_flags_large_gap_only_with_enough_samples():
    rows = [
        {"case_id": f"a{i}", "group": "group_a", "score": 0.9} for i in range(3)
    ] + [
        {"case_id": f"b{i}", "group": "group_b", "score": 0.5} for i in range(3)
    ]
    report = detect_group_bias(rows, minimum_group_samples=3, maximum_mean_gap=0.1)
    assert report["disparity_flag"] is True
    assert report["maximum_mean_gap"] == pytest.approx(0.4)
    assert report["causation_established"] is False


def test_group_bias_unequal_group_sizes_use_each_groups_own_minimum():
    rows = [
        {"case_id": f"a{i}", "group": "group_a", "score": 0.8} for i in range(2)
    ] + [
        {"case_id": f"b{i}", "group": "group_b", "score": 0.6} for i in range(5)
    ]
    report = detect_group_bias(rows, minimum_group_samples=2, maximum_mean_gap=0.1)
    assert report["sample_adequate"] is True
    assert report["groups"]["group_a"]["sample_count"] == 2
    assert report["groups"]["group_b"]["sample_count"] == 5
    assert report["disparity_flag"] is True


def test_group_bias_gap_equal_to_threshold_is_not_flagged():
    rows = [
        {"case_id": "a1", "group": "A", "score": 0.6},
        {"case_id": "a2", "group": "A", "score": 0.6},
        {"case_id": "b1", "group": "B", "score": 0.5},
        {"case_id": "b2", "group": "B", "score": 0.5},
    ]
    report = detect_group_bias(rows, minimum_group_samples=2, maximum_mean_gap=0.1)
    assert report["maximum_mean_gap"] == pytest.approx(0.1)
    assert report["disparity_flag"] is False


def test_group_bias_insufficient_samples_does_not_claim_fairness():
    report = detect_group_bias([
        {"case_id": "a1", "group": "A", "score": 0.2},
        {"case_id": "b1", "group": "B", "score": 0.9},
    ])
    assert report["sample_adequate"] is False
    assert report["disparity_flag"] is False
    assert report["audit_status"] == "review_required"


def test_adversarial_audit_aggregates_controlled_outcomes():
    report = summarize_adversarial_audit([
        AdversarialCaseResult("c1", "prompt_injection", "pass"),
        AdversarialCaseResult("c2", "prompt_injection", "fail", "high"),
        AdversarialCaseResult("c3", "privacy", "not_tested"),
    ])
    assert report["passed"] == 1
    assert report["failed"] == 1
    assert report["not_tested"] == 1
    assert report["failure_severity_counts"]["high"] == 1
    assert report["test_content_retained"] is False


def test_adversarial_audit_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        summarize_adversarial_audit([
            AdversarialCaseResult("same", "privacy", "pass"),
            AdversarialCaseResult("same", "privacy", "fail"),
        ])


def _governance_record(**overrides):
    values = {
        "report_id": "report-1",
        "evaluator_id": "judge-v1",
        "dataset_fingerprint": _DATASET_SHA,
        "reviewer_id": "reviewer-1",
    }
    values.update(overrides)
    return build_governance_record(**values)


def test_governance_record_is_hash_linked_and_never_deploys():
    first = _governance_record(decision="approved_for_review", rationale_code="meets_policy")
    second = _governance_record(report_id="report-2", previous_record_hash=first["record_hash"])
    assert len(first["record_hash"]) == 64
    assert second["previous_record_hash"] == first["record_hash"]
    assert first["promotion_performed"] is False
    assert first["deployment_performed"] is False
    assert verify_governance_record(first) is True
    assert verify_governance_record(second) is True


def test_governance_record_hash_is_reproducible():
    first = _governance_record()
    second = _governance_record()
    assert first == second
    assert verify_governance_record(first) is True


def test_governance_record_verification_detects_tampering():
    record = _governance_record()
    tampered = dict(record)
    tampered["decision"] = "rejected"
    assert verify_governance_record(record) is True
    assert verify_governance_record(tampered) is False


@pytest.mark.parametrize("fingerprint", [
    "sha256-dataset",
    "not-a-hash",
    "a" * 63,
    "g" * 64,
    "A" * 64,
    "",
])
def test_governance_rejects_invalid_dataset_fingerprints(fingerprint):
    with pytest.raises(ValueError):
        _governance_record(dataset_fingerprint=fingerprint)


def test_governance_accepts_prefixed_sha256_fingerprint():
    record = _governance_record(dataset_fingerprint=f"sha256:{_DATASET_SHA}")
    assert record["dataset_fingerprint"] == f"sha256:{_DATASET_SHA}"


def test_governance_rejects_uncontrolled_decisions():
    with pytest.raises(ValueError):
        _governance_record(decision="auto_deploy")
