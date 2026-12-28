import json

import pytest

from core.llm.evaluation_history import EvaluationHistoryStore


def _report():
    return {
        "schema": "llm_evaluation_report_v1",
        "evaluator_id": "judge_v1",
        "case_count": 2,
        "results": [
            {"case_id": "case_1", "scores": {"quality": 0.8}, "finding_codes": ["review"]},
            {"case_id": "case_2", "scores": {"quality": 0.6}, "finding_codes": []},
        ],
        "summary": {},
        "content_retained": False,
        "human_review_required": True,
        "automated_decision": False,
    }


def test_history_appends_hash_linked_sanitized_records(tmp_path):
    store = EvaluationHistoryStore(tmp_path / "history.jsonl")
    first = store.append(_report(), run_id="run_1")
    second = store.append(_report(), run_id="run_2")

    assert first["previous_record_hash"] is None
    assert second["previous_record_hash"] == first["record_hash"]
    assert store.verify()
    assert store.verify(expected_head_hash=second["record_hash"])
    assert len(store.records()) == 2
    assert store.records()[0]["summary"]["quality"]["mean"] == pytest.approx(0.7)


def test_history_rejects_duplicate_run_ids(tmp_path):
    store = EvaluationHistoryStore(tmp_path / "history.jsonl")
    store.append(_report(), run_id="same")
    with pytest.raises(ValueError, match="run_id"):
        store.append(_report(), run_id="same")


def test_history_detects_record_tampering(tmp_path):
    path = tmp_path / "history.jsonl"
    store = EvaluationHistoryStore(path)
    store.append(_report(), run_id="run_1")
    record = json.loads(path.read_text(encoding="utf-8"))
    record["summary"]["quality"]["mean"] = 0.99
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    assert store.verify() is False


def test_history_rejects_corrupt_existing_file_before_append(tmp_path):
    path = tmp_path / "history.jsonl"
    path.write_text("{broken json}\n", encoding="utf-8")
    store = EvaluationHistoryStore(path)

    with pytest.raises(ValueError, match="JSON inválido"):
        store.append(_report())


def test_history_does_not_copy_untrusted_extra_fields_or_text(tmp_path):
    report = _report()
    report["private_prompt"] = "do not persist"
    store = EvaluationHistoryStore(tmp_path / "history.jsonl")
    record = store.append(report)

    assert "private_prompt" not in str(record)
    assert "do not persist" not in (tmp_path / "history.jsonl").read_text(encoding="utf-8")



def test_history_trends_compare_first_and_latest_runs(tmp_path):
    store = EvaluationHistoryStore(tmp_path / "history.jsonl")
    first = _report()
    second = _report()
    second["results"][0]["scores"]["quality"] = 1.0
    second["results"][1]["scores"]["quality"] = 0.8
    store.append(first, run_id="first")
    store.append(second, run_id="second")

    from core.llm.evaluation_history import summarize_evaluation_trends
    trend = summarize_evaluation_trends(store.records())

    assert trend["run_count"] == 2
    assert trend["dimensions"]["quality"]["delta_first_to_latest"] == pytest.approx(0.2)


def test_reproducibility_fingerprint_is_stable_and_configuration_sensitive():
    from core.llm.evaluation_history import build_evaluation_reproducibility_fingerprint
    common = {
        "model_fingerprint": "a" * 64,
        "dataset_fingerprint": "b" * 64,
        "evaluator_version": "judge-v1",
    }
    first = build_evaluation_reproducibility_fingerprint(**common, configuration={"seed": 7})
    same = build_evaluation_reproducibility_fingerprint(**common, configuration={"seed": 7})
    changed = build_evaluation_reproducibility_fingerprint(**common, configuration={"seed": 8})

    assert first == same
    assert first["reproducibility_fingerprint"] != changed["reproducibility_fingerprint"]
    assert "seed" not in str(first)


def test_reproducibility_fingerprint_rejects_invalid_hashes():
    from core.llm.evaluation_history import build_evaluation_reproducibility_fingerprint
    with pytest.raises(ValueError, match="SHA-256"):
        build_evaluation_reproducibility_fingerprint(
            model_fingerprint="bad",
            dataset_fingerprint="b" * 64,
            evaluator_version="judge-v1",
            configuration={},
        )


def test_quality_snapshot_combines_history_and_governance_integrity(tmp_path):
    from core.llm.evaluation_history import build_evaluation_quality_snapshot
    from core.llm.evaluation_governance import build_governance_record

    store = EvaluationHistoryStore(tmp_path / "history.jsonl")
    store.append(_report(), run_id="run_1")
    governance = build_governance_record(
        report_id="report-1",
        evaluator_id="judge-v1",
        dataset_fingerprint="c" * 64,
        reviewer_id="reviewer-1",
    )
    snapshot = build_evaluation_quality_snapshot(store, [governance])

    assert snapshot["history_integrity_valid"] is True
    assert snapshot["governance_integrity_valid_count"] == 1
    assert snapshot["automated_decision"] is False
    assert snapshot["promotion_performed"] is False


def test_trend_summary_rejects_different_case_sets(tmp_path):
    from core.llm.evaluation_history import summarize_evaluation_trends
    store = EvaluationHistoryStore(tmp_path / "history.jsonl")
    store.append(_report(), run_id="run_1")
    other = _report()
    other["results"][1]["case_id"] = "case_3"
    store.append(other, run_id="run_2")

    with pytest.raises(ValueError, match="mismos casos"):
        summarize_evaluation_trends(store.records())



def test_history_rejects_uncontrolled_case_ids(tmp_path):
    report = _report()
    report["results"][0]["case_id"] = "private prompt text"
    store = EvaluationHistoryStore(tmp_path / "history.jsonl")

    with pytest.raises(ValueError, match="identificador controlado"):
        store.append(report)


def test_history_rejects_wrong_report_schema(tmp_path):
    report = _report()
    report["schema"] = "unknown_schema"
    store = EvaluationHistoryStore(tmp_path / "history.jsonl")

    with pytest.raises(ValueError, match="schema"):
        store.append(report)
