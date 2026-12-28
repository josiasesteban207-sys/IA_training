import json

import pytest

from core.llm.benchmark import (
    bootstrap_paired_delta,
    compare_benchmark_outputs,
    compare_benchmark_outputs_with_confidence,
)
from core.llm.benchmark_dataset import inspect_benchmark_jsonl
from core.llm.benchmark_report import save_benchmark_report


def _write_cases(path, records):
    path.write_text(
        "".join(json.dumps(item) + "\n" for item in records),
        encoding="utf-8",
    )
    return path


def test_benchmark_inspection_validates_without_retaining_content(tmp_path):
    path = _write_cases(
        tmp_path / "heldout.jsonl",
        [
            {"id": "case-1", "prompt": "private prompt one", "reference": "answer one"},
            {"id": "case-2", "prompt": "private prompt two", "reference": "answer two"},
        ],
    )

    report = inspect_benchmark_jsonl(path)

    assert report["record_count"] == 2
    assert report["content_retained"] is False
    assert report["absolute_path_retained"] is False
    assert "private prompt" not in str(report)
    assert report["truncated_scan"] is False


def test_benchmark_inspection_detects_real_truncation_and_exact_end(tmp_path):
    records = [
        {"prompt": f"prompt {i}", "reference": f"answer {i}"}
        for i in range(3)
    ]
    path = _write_cases(tmp_path / "three.jsonl", records)
    assert inspect_benchmark_jsonl(path, max_records=2)["truncated_scan"] is True

    exact_path = _write_cases(tmp_path / "two.jsonl", records[:2])
    assert inspect_benchmark_jsonl(exact_path, max_records=2)["truncated_scan"] is False


def test_benchmark_inspection_rejects_duplicate_ids_and_bad_records(tmp_path):
    duplicate = _write_cases(
        tmp_path / "duplicate.jsonl",
        [
            {"id": "same", "prompt": "p1", "reference": "r1"},
            {"id": "same", "prompt": "p2", "reference": "r2"},
        ],
    )
    with pytest.raises(ValueError, match="duplicado"):
        inspect_benchmark_jsonl(duplicate)

    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text('{"prompt": "p"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="reference"):
        inspect_benchmark_jsonl(malformed)


def test_paired_benchmark_comparison_reports_lexical_metrics_only():
    references = ["the blue sky", "two green trees", "a quiet river"]
    baseline = ["the blue sky", "green trees", "a river"]
    candidate = ["the blue sky", "two green trees", "a quiet river"]

    report = compare_benchmark_outputs(baseline, candidate, references)

    assert report["case_count"] == 3
    assert report["candidate_token_f1_macro"] > report["baseline_token_f1_macro"]
    assert report["semantic_quality_assessed"] is False
    assert report["promotion_performed"] is False
    assert report["deployment_performed"] is False


def test_paired_benchmark_requires_aligned_nonempty_sequences():
    with pytest.raises(ValueError):
        compare_benchmark_outputs(["a"], ["a", "b"], ["a"])
    with pytest.raises(ValueError):
        compare_benchmark_outputs([], [], [])


def test_bootstrap_is_reproducible_and_requires_improvement():
    first = bootstrap_paired_delta(
        [0.4] * 20, samples=500, seed=7, min_improvement=0.1
    )
    second = bootstrap_paired_delta(
        [0.4] * 20, samples=500, seed=7, min_improvement=0.1
    )

    assert first == second
    assert first["ci_lower"] > 0.1
    assert first["eligible_for_human_review"] is True
    assert first["promotion_performed"] is False


def test_bootstrap_does_not_approve_uncertain_or_regressing_candidate():
    report = bootstrap_paired_delta(
        [-0.1, 0.1, -0.05, 0.05] * 10,
        samples=500,
        seed=11,
        min_improvement=0.01,
    )
    assert report["eligible_for_human_review"] is False


def test_confidence_comparison_combines_metrics_and_review_gate():
    references = ["alpha beta", "gamma delta", "epsilon zeta"]
    baseline = ["alpha", "gamma", "epsilon"]
    candidate = references

    report = compare_benchmark_outputs_with_confidence(
        baseline,
        candidate,
        references,
        bootstrap_samples=300,
        min_improvement=0.01,
    )

    assert report["status"] == "eligible_for_human_review"
    assert report["human_review_required"] is True
    assert report["promotion_performed"] is False


def test_benchmark_report_is_atomic_and_refuses_overwrite(tmp_path):
    path = tmp_path / "reports" / "benchmark.json"
    report = {"status": "eligible_for_human_review", "score": 0.9}

    saved = save_benchmark_report(report, path)

    assert saved.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == report
    with pytest.raises(FileExistsError):
        save_benchmark_report({"score": 0.1}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == report


def test_benchmark_report_rejects_non_finite_values(tmp_path):
    with pytest.raises(ValueError):
        save_benchmark_report({"score": float("nan")}, tmp_path / "report.json")


def test_bootstrap_rejects_excessive_computation_budget():
    with pytest.raises(ValueError, match="presupuesto"):
        bootstrap_paired_delta([0.1] * 1001, samples=10000)


def test_public_tokenizer_is_unicode_aware_and_normalizes_punctuation():
    from core.llm import tokenize_text

    assert tokenize_text("¡Hola, mundo!") == ["hola", "mundo"]
