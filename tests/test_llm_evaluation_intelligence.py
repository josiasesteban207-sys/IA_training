import pytest

from core.llm.evaluation_intelligence import (
    analyze_evaluation_regressions,
    derive_evaluation_thresholds,
)


def _report(values, *, evaluator_id="judge_v1", case_ids=None):
    ids = case_ids or [f"case_{index}" for index in range(len(values))]
    return {
        "schema": "llm_evaluation_report_v1",
        "evaluator_id": evaluator_id,
        "case_count": len(values),
        "results": [
            {"case_id": case_id, "scores": {"quality": score, "grounding": min(1.0, score + 0.05)}}
            for case_id, score in zip(ids, values)
        ],
        "summary": {},
        "content_retained": False,
        "human_review_required": True,
        "automated_decision": False,
    }


def test_detects_material_regression_with_paired_confidence_interval():
    baseline = _report([0.9] * 20)
    candidate = _report([0.6] * 20)

    result = analyze_evaluation_regressions(
        baseline, candidate, thresholds=0.05, bootstrap_samples=200, seed=7
    )

    assert result["overall_status"] == "regression_detected"
    assert result["dimensions"]["quality"]["status"] == "regression"
    assert result["dimensions"]["quality"]["confidence_interval"]["upper"] == pytest.approx(-0.3)
    assert result["automated_decision"] is False
    assert result["promotion_performed"] is False


def test_marks_small_sample_as_insufficient_evidence():
    baseline = _report([0.9, 0.9, 0.9])
    candidate = _report([0.5, 0.5, 0.5])

    result = analyze_evaluation_regressions(
        baseline, candidate, thresholds=0.05, bootstrap_samples=100, minimum_cases=5
    )

    assert result["overall_status"] == "insufficient_evidence"
    assert result["dimensions"]["quality"]["status"] == "insufficient_evidence"


def test_bootstrap_result_is_deterministic_for_same_seed():
    baseline = _report([0.8, 0.7, 0.9, 0.6] * 4)
    candidate = _report([0.8, 0.65, 0.9, 0.55] * 4)

    first = analyze_evaluation_regressions(baseline, candidate, bootstrap_samples=250, seed=11)
    second = analyze_evaluation_regressions(baseline, candidate, bootstrap_samples=250, seed=11)

    assert first == second


def test_supports_dimension_specific_thresholds():
    baseline = _report([0.9] * 12)
    candidate = _report([0.84] * 12)

    result = analyze_evaluation_regressions(
        baseline, candidate,
        thresholds={"quality": 0.03, "grounding": 0.10},
        bootstrap_samples=100,
    )

    assert result["dimensions"]["quality"]["maximum_allowed_drop"] == 0.03
    assert result["dimensions"]["grounding"]["maximum_allowed_drop"] == 0.10


def test_rejects_different_case_sets():
    baseline = _report([0.8] * 10)
    candidate = _report([0.8] * 10, case_ids=[f"other_{i}" for i in range(10)])

    with pytest.raises(ValueError, match="mismos casos"):
        analyze_evaluation_regressions(baseline, candidate, bootstrap_samples=100)


def test_rejects_different_evaluators():
    baseline = _report([0.8] * 10)
    candidate = _report([0.8] * 10, evaluator_id="judge_v2")

    with pytest.raises(ValueError, match="mismo evaluator_id"):
        analyze_evaluation_regressions(baseline, candidate, bootstrap_samples=100)


def test_rejects_incomplete_dimension_threshold_mapping():
    baseline = _report([0.8] * 10)
    candidate = _report([0.8] * 10)

    with pytest.raises(ValueError, match="exactamente todas"):
        analyze_evaluation_regressions(
            baseline, candidate, thresholds={"quality": 0.1}, bootstrap_samples=100
        )


def test_rejects_invalid_bootstrap_configuration():
    baseline = _report([0.8] * 10)
    candidate = _report([0.8] * 10)

    with pytest.raises(ValueError, match="bootstrap_samples"):
        analyze_evaluation_regressions(
            baseline, candidate, bootstrap_samples=99
        )


def test_derives_thresholds_from_historical_run_volatility():
    reports = [
        _report([0.80] * 10),
        _report([0.82] * 10),
        _report([0.78] * 10),
    ]

    result = derive_evaluation_thresholds(reports, minimum_drop=0.01, volatility_multiplier=2.0)

    assert result["schema"] == "llm_evaluation_thresholds_v1"
    assert result["dimensions"]["quality"]["threshold"] >= 0.01
    assert result["dimensions"]["quality"]["run_count"] == 3
    assert result["automated_decision"] is False


def test_threshold_derivation_requires_three_comparable_runs():
    with pytest.raises(ValueError, match="al menos 3"):
        derive_evaluation_thresholds([_report([0.8] * 10), _report([0.9] * 10)])


def test_threshold_derivation_rejects_different_case_sets():
    reports = [
        _report([0.8] * 10),
        _report([0.9] * 10),
        _report([0.85] * 10, case_ids=[f"different_{i}" for i in range(10)]),
    ]

    with pytest.raises(ValueError, match="mismos casos"):
        derive_evaluation_thresholds(reports)


def test_derived_threshold_bundle_can_be_passed_directly_to_regression_analysis():
    history = [
        _report([0.80] * 12),
        _report([0.82] * 12),
        _report([0.78] * 12),
    ]
    thresholds = derive_evaluation_thresholds(history)
    baseline = _report([0.80] * 12)
    candidate = _report([0.79] * 12)

    result = analyze_evaluation_regressions(
        baseline, candidate, thresholds=thresholds, bootstrap_samples=100
    )

    assert result["dimensions"]["quality"]["maximum_allowed_drop"] == pytest.approx(
        thresholds["dimensions"]["quality"]["threshold"]
    )


def test_rejects_historical_thresholds_from_different_evaluator():
    history = [
        _report([0.80] * 12, evaluator_id="judge_v1"),
        _report([0.82] * 12, evaluator_id="judge_v1"),
        _report([0.78] * 12, evaluator_id="judge_v1"),
    ]
    thresholds = derive_evaluation_thresholds(history)

    with pytest.raises(ValueError, match="mismo evaluator_id"):
        analyze_evaluation_regressions(
            _report([0.8] * 12, evaluator_id="judge_v2"),
            _report([0.7] * 12, evaluator_id="judge_v2"),
            thresholds=thresholds,
            bootstrap_samples=100,
        )


def test_historical_thresholds_require_exact_same_case_set():
    history = [
        _report([0.80] * 12),
        _report([0.82] * 12),
        _report([0.78] * 12),
    ]
    thresholds = derive_evaluation_thresholds(history)
    baseline = _report([0.80] * 12, case_ids=[f"new_case_{i}" for i in range(12)])
    candidate = _report([0.79] * 12, case_ids=[f"new_case_{i}" for i in range(12)])

    with pytest.raises(ValueError, match="mismo conjunto de casos"):
        analyze_evaluation_regressions(
            baseline, candidate, thresholds=thresholds, bootstrap_samples=100
        )


def test_rejects_malformed_historical_dimension_configuration():
    history = [
        _report([0.80] * 12),
        _report([0.82] * 12),
        _report([0.78] * 12),
    ]
    thresholds = derive_evaluation_thresholds(history)
    thresholds["dimensions"]["quality"] = "invalid"

    with pytest.raises(ValueError, match="debe ser un mapping"):
        analyze_evaluation_regressions(
            _report([0.80] * 12),
            _report([0.79] * 12),
            thresholds=thresholds,
            bootstrap_samples=100,
        )


def test_bootstrap_budget_accounts_for_all_dimensions():
    baseline = _report([0.8] * 120)
    candidate = _report([0.8] * 120)

    with pytest.raises(ValueError, match="operaciones de puntuación"):
        analyze_evaluation_regressions(
            baseline, candidate, bootstrap_samples=50000, minimum_cases=2
        )
