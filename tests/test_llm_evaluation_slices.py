import pytest

from core.llm.evaluation_slices import analyze_evaluation_slices


def _rows(group_values, *, dimensions=("quality",)):
    rows = []
    for group, values in group_values.items():
        for index, value in enumerate(values):
            rows.append({
                "case_id": f"{group}_{index}",
                "group": group,
                "scores": {dimension: value for dimension in dimensions},
            })
    return rows


def test_detects_clear_group_disparity_with_adjusted_interval():
    rows = _rows({"group_a": [0.95] * 12, "group_b": [0.40] * 12})
    report = analyze_evaluation_slices(
        rows, minimum_group_samples=10, maximum_mean_gap=0.10,
        bootstrap_samples=200, seed=7,
    )
    quality = report["dimensions"]["quality"]
    assert report["overall_status"] == "disparity_signal"
    assert quality["status"] == "disparity_signal"
    assert quality["maximum_mean_gap"] == pytest.approx(0.55)
    assert quality["confidence_interval"]["lower"] == pytest.approx(0.55)
    assert quality["confidence_interval"]["familywise_adjustment"] == "bonferroni"
    assert quality["confidence_interval"]["familywise_confidence_level"] == pytest.approx(0.95)
    assert quality["confidence_interval"]["level"] == pytest.approx(0.95)
    assert report["causation_established"] is False
    assert report["automated_decision"] is False


def test_marks_small_groups_as_insufficient_evidence():
    report = analyze_evaluation_slices(
        _rows({"A": [0.1, 0.2], "B": [0.8, 0.9]}),
        minimum_group_samples=3,
        bootstrap_samples=100,
    )
    assert report["sample_adequate"] is False
    assert report["overall_status"] == "insufficient_evidence"
    assert report["dimensions"]["quality"]["status"] == "insufficient_evidence"


def test_reports_watch_when_gap_exceeds_limit_but_interval_overlaps_limit():
    rows = _rows({
        "A": [0.9, 0.5, 0.9, 0.5, 0.9, 0.5, 0.9, 0.5],
        "B": [0.8, 0.4, 0.8, 0.4, 0.8, 0.4, 0.8, 0.4],
    })
    report = analyze_evaluation_slices(
        rows, minimum_group_samples=5, maximum_mean_gap=0.05,
        bootstrap_samples=300, seed=4,
    )
    assert report["dimensions"]["quality"]["status"] == "watch"


def test_no_material_gap_when_groups_have_equal_scores():
    report = analyze_evaluation_slices(
        _rows({"A": [0.7] * 8, "B": [0.7] * 8}),
        minimum_group_samples=5,
        bootstrap_samples=100,
    )
    assert report["overall_status"] == "no_material_gap_detected"


def test_supports_multiple_dimensions_and_adjusts_for_all_comparisons():
    rows = _rows(
        {"A": [0.9] * 6, "B": [0.7] * 6, "C": [0.8] * 6},
        dimensions=("quality", "grounding"),
    )
    report = analyze_evaluation_slices(rows, minimum_group_samples=5, bootstrap_samples=100)
    assert set(report["dimensions"]) == {"quality", "grounding"}
    assert report["dimensions"]["quality"]["pairwise_comparison_count"] == 3
    assert report["dimensions"]["quality"]["confidence_interval"]["comparisons"] == 6
    assert report["dimensions"]["quality"]["confidence_interval"]["level"] == pytest.approx(1 - 0.05 / 6)


def test_bootstrap_is_reproducible_for_same_seed():
    rows = _rows({"A": [0.8, 0.7, 0.9, 0.6] * 3, "B": [0.7, 0.6, 0.8, 0.5] * 3})
    first = analyze_evaluation_slices(rows, bootstrap_samples=150, seed=17)
    second = analyze_evaluation_slices(rows, bootstrap_samples=150, seed=17)
    assert first == second


def test_rejects_duplicate_case_ids():
    rows = _rows({"A": [0.5, 0.6], "B": [0.5, 0.6]})
    rows[1]["case_id"] = rows[0]["case_id"]
    with pytest.raises(ValueError, match="únicos"):
        analyze_evaluation_slices(rows, bootstrap_samples=100)


def test_requires_at_least_two_groups():
    with pytest.raises(ValueError, match="dos grupos"):
        analyze_evaluation_slices(_rows({"A": [0.5, 0.6]}), bootstrap_samples=100)


def test_rejects_inconsistent_dimensions():
    rows = [
        {"case_id": "a1", "group": "A", "scores": {"quality": 0.8}},
        {"case_id": "a2", "group": "A", "scores": {"grounding": 0.7}},
        {"case_id": "b1", "group": "B", "scores": {"quality": 0.6}},
    ]
    with pytest.raises(ValueError, match="mismas dimensiones"):
        analyze_evaluation_slices(rows, bootstrap_samples=100)


@pytest.mark.parametrize("score", [True, float("nan"), float("inf"), -0.1, 1.1, "0.5"])
def test_rejects_invalid_scores(score):
    rows = _rows({"A": [0.5, 0.6], "B": [0.7, 0.8]})
    rows[0]["scores"]["quality"] = score
    with pytest.raises(ValueError, match="score|numérico|finito"):
        analyze_evaluation_slices(rows, bootstrap_samples=100)


def test_rejects_invalid_group_label():
    rows = _rows({"A": [0.5, 0.6], "B": [0.7, 0.8]})
    rows[0]["group"] = ""
    with pytest.raises(ValueError, match="group"):
        analyze_evaluation_slices(rows, bootstrap_samples=100)


def test_rejects_invalid_bootstrap_configuration():
    rows = _rows({"A": [0.5, 0.6], "B": [0.7, 0.8]})
    with pytest.raises(ValueError, match="bootstrap_samples"):
        analyze_evaluation_slices(rows, bootstrap_samples=99)


def test_rejects_invalid_confidence_level():
    rows = _rows({"A": [0.5, 0.6], "B": [0.7, 0.8]})
    with pytest.raises(ValueError, match="confidence_level"):
        analyze_evaluation_slices(rows, confidence_level=1.0, bootstrap_samples=100)


def test_bootstrap_budget_counts_all_pairwise_dimensions():
    rows = _rows(
        {"A": [0.5] * 300, "B": [0.6] * 300},
        dimensions=("quality", "grounding"),
    )
    with pytest.raises(ValueError, match="presupuesto bootstrap"):
        analyze_evaluation_slices(rows, bootstrap_samples=20000, minimum_group_samples=2)


def test_rejects_non_mapping_records():
    with pytest.raises(TypeError, match="mapping"):
        analyze_evaluation_slices([None], bootstrap_samples=100)
