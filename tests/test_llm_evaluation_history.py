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
