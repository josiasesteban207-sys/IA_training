from pathlib import Path

import pytest

from core.durable_execution_ledger import (
    DurableExecutionLedger,
    LedgerCorruptionError,
)


def test_journal_persists_events_and_replays_state(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    ledger = DurableExecutionLedger(path)

    started = ledger.begin(
        plan_id="plan-1", idempotency_key="idem-1", approval_id="approval-1"
    )
    finished = ledger.finish(
        plan_id="plan-1", idempotency_key="idem-1",
        success=True, result_reference="artifact:1",
    )

    reopened = DurableExecutionLedger(path)
    assert len(reopened.events) == 2
    assert started.event_hash == reopened.events[0].event_hash
    assert finished.event_hash == reopened.events[1].event_hash
    assert reopened.verify() is True
    recovered = reopened.recover()
    assert len(recovered) == 1
    assert recovered[0].status == "succeeded"


def test_recovery_marks_started_operation_unknown_without_retry(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    ledger = DurableExecutionLedger(path)
    ledger.begin(plan_id="plan-1", idempotency_key="idem-1")

    recovered = DurableExecutionLedger(path).recover()

    assert len(recovered) == 1
    assert recovered[0].status == "unknown"
    assert len(DurableExecutionLedger(path).events) == 2
    with pytest.raises(ValueError, match="ya existe"):
        DurableExecutionLedger(path).begin(
            plan_id="plan-1", idempotency_key="idem-1"
        )


def test_journal_rejects_duplicate_or_mismatched_completion(tmp_path: Path):
    ledger = DurableExecutionLedger(tmp_path / "ledger.jsonl")
    with pytest.raises(ValueError, match="No existe"):
        ledger.finish(
            plan_id="plan-1", idempotency_key="missing", success=True
        )
    ledger.begin(plan_id="plan-1", idempotency_key="idem-1")
    with pytest.raises(ValueError, match="coincidente"):
        ledger.finish(
            plan_id="other-plan", idempotency_key="idem-1", success=True
        )
    ledger.finish(plan_id="plan-1", idempotency_key="idem-1", success=False)
    with pytest.raises(ValueError, match="ya no está pendiente"):
        ledger.finish(
            plan_id="plan-1", idempotency_key="idem-1", success=True
        )


def test_journal_detects_modified_event(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    ledger = DurableExecutionLedger(path)
    ledger.begin(plan_id="plan-1", idempotency_key="idem-1")
    raw = path.read_text(encoding="utf-8")
    path.write_text(raw.replace('"plan-1"', '"plan-X"', 1), encoding="utf-8")

    with pytest.raises(LedgerCorruptionError, match="Hash inválido"):
        DurableExecutionLedger(path)


def test_journal_detects_truncated_last_line(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    DurableExecutionLedger(path).begin(
        plan_id="plan-1", idempotency_key="idem-1"
    )
    path.write_bytes(path.read_bytes()[:-5])

    with pytest.raises(LedgerCorruptionError):
        DurableExecutionLedger(path)


def test_recovery_is_idempotent_and_keeps_terminal_states(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    ledger = DurableExecutionLedger(path)
    ledger.begin(plan_id="plan-1", idempotency_key="idem-1")
    ledger.finish(plan_id="plan-1", idempotency_key="idem-1", success=True)
    ledger.begin(plan_id="plan-2", idempotency_key="idem-2")

    first = ledger.recover()
    second = DurableExecutionLedger(path).recover()

    assert [(item.idempotency_key, item.status) for item in first] == [
        ("idem-1", "succeeded"), ("idem-2", "unknown")
    ]
    assert first == second
    assert len(DurableExecutionLedger(path).events) == 4
