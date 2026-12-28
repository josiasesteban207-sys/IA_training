import pytest

from core.llm.evaluation_robustness import analyze_evaluation_robustness


def _reports(values_by_run, *, evaluator_id="judge_v1", dimensions=("quality",)):
    reports = []
    for values in values_by_run:
        reports.append({
            "evaluator_id": evaluator_id,
            "results": [
                {
                    "case_id": case_id,
                    "scores": {dimension: score for dimension, score in zip(dimensions, scores)},
                }
                for case_id, scores in values.items()
            ],
        })
    return reports


def test_detects_case_level_instability():
    reports = _reports([
        {"case_a": (0.9,), "case_b": (0.8,)},
        {"case_a": (0.4,), "case_b": (0.8,)},
        {"case_a": (0.9,), "case_b": (0.8,)},
    ])
    result = analyze_evaluation_robustness(reports, stability_tolerance=0.10)
    quality = result["dimensions"]["quality"]
    assert result["overall_status"] == "instability_signal"
    assert quality["unstable_case_ids"] == ["case_a"]
    assert quality["case_stability"]["case_a"]["standard_deviation"] > 0.10
    assert quality["case_stability"]["case_b"]["standard_deviation"] == 0


def test_reports_stable_when_all_case_scores_match():
    reports = _reports([
        {"case_a": (0.9,), "case_b": (0.8,)},
        {"case_a": (0.9,), "case_b": (0.8,)},
        {"case_a": (0.9,), "case_b": (0.8,)},
    ])
    result = analyze_evaluation_robustness(reports)
    assert result["overall_status"] == "stable"
    assert result["dimensions"]["quality"]["unstable_case_count"] == 0


def test_marks_too_few_runs_as_insufficient_evidence():
    reports = _reports([
        {"case_a": (0.9,), "case_b": (0.8,)},
        {"case_a": (0.4,), "case_b": (0.8,)},
    ])
    result = analyze_evaluation_robustness(reports, minimum_runs=3)
    assert result["overall_status"] == "insufficient_evidence"
    assert result["dimensions"]["quality"]["status"] == "insufficient_evidence"


def test_supports_per_dimension_tolerances():
    reports = _reports([
        {"case_a": (0.9, 0.9), "case_b": (0.8, 0.7)},
        {"case_a": (0.7, 0.8), "case_b": (0.8, 0.7)},
        {"case_a": (0.9, 0.9), "case_b": (0.8, 0.7)},
    ], dimensions=("quality", "grounding"))
    result = analyze_evaluation_robustness(
        reports, stability_tolerance={"quality": 0.10, "grounding": 0.20}
    )
    assert result["dimensions"]["quality"]["status"] == "instability_signal"
    assert result["dimensions"]["grounding"]["status"] == "stable"


def test_reports_percentile_and_maximum_dispersion():
    reports = _reports([
        {f"case_{i}": (0.5,) for i in range(20)},
        {f"case_{i}": (0.5 + (0.2 if i == 19 else 0.01),) for i in range(20)},
        {f"case_{i}": (0.5,) for i in range(20)},
    ])
    result = analyze_evaluation_robustness(reports, stability_tolerance=0.01)
    quality = result["dimensions"]["quality"]
    assert quality["maximum_case_standard_deviation"] > quality["p95_case_standard_deviation"]
    assert quality["unstable_case_count"] == 1


def test_rejects_incompatible_evaluators():
    reports = _reports([
        {"case_a": (0.9,), "case_b": (0.8,)},
        {"case_a": (0.8,), "case_b": (0.7,)},
        {"case_a": (0.9,), "case_b": (0.8,)},
    ])
    reports[1]["evaluator_id"] = "other_judge"
    with pytest.raises(ValueError, match="mismo evaluator_id"):
        analyze_evaluation_robustness(reports)


def test_rejects_different_case_sets():
    reports = _reports([
        {"case_a": (0.9,), "case_b": (0.8,)},
        {"case_a": (0.8,), "case_c": (0.7,)},
        {"case_a": (0.9,), "case_b": (0.8,)},
    ])
    with pytest.raises(ValueError, match="exactamente los mismos casos"):
        analyze_evaluation_robustness(reports)


def test_rejects_dimension_mismatch():
    reports = _reports([
        {"case_a": (0.9, 0.8), "case_b": (0.8, 0.7)},
        {"case_a": (0.8,), "case_b": (0.7,)},
    ], dimensions=("quality", "grounding"))
    with pytest.raises(ValueError, match="mismas dimensiones"):
        analyze_evaluation_robustness(reports)


@pytest.mark.parametrize("tolerance", [True, float("nan"), float("inf"), -0.1, 1.1, "0.2"])
def test_rejects_invalid_tolerance(tolerance):
    reports = _reports([
        {"case_a": (0.9,), "case_b": (0.8,)},
        {"case_a": (0.8,), "case_b": (0.7,)},
        {"case_a": (0.9,), "case_b": (0.8,)},
    ])
    with pytest.raises(ValueError, match="stability_tolerance"):
        analyze_evaluation_robustness(reports, stability_tolerance=tolerance)


def test_rejects_partial_dimension_tolerance_mapping():
    reports = _reports([
        {"case_a": (0.9, 0.8), "case_b": (0.8, 0.7)},
        {"case_a": (0.8, 0.8), "case_b": (0.7, 0.7)},
    ], dimensions=("quality", "grounding"))
    with pytest.raises(ValueError, match="exactamente todas las dimensiones"):
        analyze_evaluation_robustness(reports, stability_tolerance={"quality": 0.1})


@pytest.mark.parametrize("minimum_runs", [True, 1, 101, 2.5])
def test_rejects_invalid_minimum_runs(minimum_runs):
    reports = _reports([
        {"case_a": (0.9,), "case_b": (0.8,)},
        {"case_a": (0.8,), "case_b": (0.7,)},
    ])
    with pytest.raises(ValueError, match="minimum_runs"):
        analyze_evaluation_robustness(reports, minimum_runs=minimum_runs)


def test_rejects_too_many_reports():
    reports = _reports([
        {"case_a": (0.9,), "case_b": (0.8,)}
        for _ in range(101)
    ])
    with pytest.raises(ValueError, match="entre 2 y 100"):
        analyze_evaluation_robustness(reports)


def test_rejects_non_sequence_reports():
    with pytest.raises(TypeError, match="secuencia"):
        analyze_evaluation_robustness("not reports")
