import pytest

from core.llm.semantic_evaluation import (
    EvaluationCase,
    EvaluationResult,
    EvidenceAuditEntry,
    build_evidence_audit,
    compare_evaluation_reports,
    run_evaluation,
    summarize_run_consistency,
)


class StubEvaluator:
    evaluator_id = "stub_judge_v1"

    def __init__(self, score=0.8):
        self.score = score

    def evaluate(self, case):
        return EvaluationResult(
            case_id=case.case_id,
            scores={"relevance": self.score, "grounding": 0.7},
            finding_codes=("needs_human_check",),
        )


def _case(case_id="case-1"):
    return EvaluationCase(
        case_id=case_id,
        prompt="private prompt",
        candidate="private generated answer",
        reference="private reference",
        evidence=("private evidence excerpt",),
    )


def _report(score, case_ids=("case-1", "case-2")):
    return {
        "evaluator_id": "stub_judge_v1",
        "results": [
            {
                "case_id": case_id,
                "scores": {"relevance": score, "grounding": 0.7},
                "finding_codes": [],
            }
            for case_id in case_ids
        ],
    }


def test_pluggable_evaluator_returns_numeric_report_without_text():
    report = run_evaluation([_case(), _case("case-2")], StubEvaluator())

    assert report["case_count"] == 2
    assert report["evaluator_id"] == "stub_judge_v1"
    assert report["summary"]["relevance"]["mean"] == 0.8
    assert report["human_review_required"] is True
    assert report["automated_decision"] is False
    assert "private prompt" not in str(report)
    assert "private generated answer" not in str(report)
    assert "private evidence excerpt" not in str(report)


def test_evaluation_case_validates_required_text_and_evidence():
    with pytest.raises(ValueError, match="prompt"):
        EvaluationCase("case-1", " ", "candidate")
    with pytest.raises(TypeError, match="evidence"):
        EvaluationCase("case-1", "prompt", "candidate", evidence="not-a-tuple")


def test_evaluation_rejects_duplicate_case_ids():
    with pytest.raises(ValueError, match="únicos"):
        run_evaluation([_case(), _case()], StubEvaluator())


def test_evaluation_rejects_scores_outside_unit_interval():
    with pytest.raises(ValueError, match="entre 0 y 1"):
        run_evaluation([_case()], StubEvaluator(score=1.2))


def test_evaluation_rejects_mismatched_case_id_from_plugin():
    class WrongCaseEvaluator:
        evaluator_id = "wrong_case"

        def evaluate(self, case):
            return EvaluationResult("other-case", {"quality": 0.5})

    with pytest.raises(ValueError, match="case_id"):
        run_evaluation([_case()], WrongCaseEvaluator())


def test_evaluation_requires_consistent_dimensions_across_cases():
    class ChangingEvaluator:
        evaluator_id = "changing_dims"

        def evaluate(self, case):
            scores = {"quality": 0.5} if case.case_id == "case-1" else {"relevance": 0.5}
            return EvaluationResult(case.case_id, scores)

    with pytest.raises(ValueError, match="dimensiones"):
        run_evaluation([_case(), _case("case-2")], ChangingEvaluator())


def test_evidence_audit_aggregates_explicit_labels_without_evidence_text():
    report = build_evidence_audit([
        EvidenceAuditEntry("case-1", "supported", "none", 2),
        EvidenceAuditEntry("case-2", "unsupported", "present", 1),
        EvidenceAuditEntry("case-3", "unverified", "unreviewed", 0),
    ])

    assert report["support_status_counts"] == {
        "supported": 1, "unsupported": 1, "unverified": 1
    }
    assert report["contradiction_status_counts"] == {
        "none": 1, "present": 1, "unreviewed": 1
    }
    assert report["total_evidence_items"] == 3
    assert report["factuality_automatically_verified"] is False
    assert report["evidence_text_retained"] is False


def test_evidence_audit_rejects_unknown_status_and_duplicate_ids():
    with pytest.raises(ValueError, match="support_status"):
        build_evidence_audit([EvidenceAuditEntry("case-1", "maybe", "none", 0)])
    with pytest.raises(ValueError, match="únicos"):
        build_evidence_audit([
            EvidenceAuditEntry("same", "supported", "none", 1),
            EvidenceAuditEntry("same", "supported", "none", 1),
        ])


def test_run_consistency_marks_identical_runs_stable():
    report = summarize_run_consistency([_report(0.8), _report(0.8)])

    assert report["consistent"] is True
    assert report["dimensions"]["relevance"]["range"] == 0.0
    assert report["run_count"] == 2


def test_run_consistency_detects_unstable_dimensions():
    report = summarize_run_consistency(
        [_report(0.3), _report(0.9)],
        stability_tolerance=0.2,
    )

    assert report["consistent"] is False
    assert report["dimensions"]["relevance"]["stable"] is False


def test_run_consistency_requires_identical_case_sets():
    with pytest.raises(ValueError, match="mismos casos"):
        summarize_run_consistency([_report(0.5), _report(0.6, ("case-1", "case-3"))])


def test_comparison_reports_candidate_minus_baseline_per_dimension():
    report = compare_evaluation_reports(_report(0.4), _report(0.8))

    assert report["dimensions"]["relevance"]["delta_candidate_minus_baseline"] == pytest.approx(0.4)
    assert report["dimensions"]["grounding"]["delta_candidate_minus_baseline"] == 0.0
    assert report["human_review_required"] is True
    assert report["promotion_performed"] is False


def test_comparison_rejects_different_evaluators_or_case_sets():
    other = _report(0.8)
    other["evaluator_id"] = "another_judge"
    with pytest.raises(ValueError, match="evaluator_id"):
        compare_evaluation_reports(_report(0.5), other)
    with pytest.raises(ValueError, match="mismos casos"):
        compare_evaluation_reports(_report(0.5), _report(0.8, ("case-1", "case-3")))


def test_comparison_rejects_inconsistent_dimensions():
    malformed = _report(0.8)
    malformed["results"][1]["scores"] = {"relevance": 0.8}
    with pytest.raises(ValueError, match="dimensiones"):
        compare_evaluation_reports(_report(0.5), malformed)
