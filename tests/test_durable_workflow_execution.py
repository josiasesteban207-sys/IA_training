from datetime import datetime, timedelta, timezone

import pytest

from core.automation_workflows import WorkflowDefinition, WorkflowStep, create_workflow_plan
from core.durable_execution_ledger import DurableExecutionLedger, LedgerCorruptionError
from core.durable_workflow_execution import execute_durable_workflow, inspect_durable_workflow_recovery
from core.supervised_automation import (
    ActionRequest, ActionResult, AutomationPolicy, PolicyRegistry,
    record_human_approval,
)


NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)


class Adapter:
    def __init__(self, results=None, raises=False):
        self.calls = []
        self.results = list(results or [])
        self.raises = raises

    def execute(self, action, parameters, *, idempotency_key):
        self.calls.append(idempotency_key)
        if self.raises:
            raise RuntimeError("adapter outcome unavailable")
        if self.results:
            return self.results.pop(0)
        return ActionResult(True, "artifact:ok", 0.1, False)

    def rollback(self, action, parameters, *, idempotency_key):
        return True


def setup_plan():
    registry = PolicyRegistry()
    registry.register(AutomationPolicy(
        policy_id="policy-main",
        allowed_actions=frozenset({"run_evaluation", "export_report"}),
        maximum_risk="low",
        maximum_runtime_seconds=10,
        maximum_executions=1,
    ))
    workflow = WorkflowDefinition(
        "workflow-durable",
        "operator-1",
        (
            WorkflowStep(
                "evaluate",
                ActionRequest(
                    "req-evaluate", "operator-1", "run_evaluation",
                    {"dataset": "ds-v1"}, idempotency_key="durable-evaluate",
                ),
                "policy-main",
            ),
            WorkflowStep(
                "report",
                ActionRequest(
                    "req-report", "operator-1", "export_report",
                    {"format": "json"}, idempotency_key="durable-report",
                ),
                "policy-main",
                depends_on=("evaluate",),
            ),
        ),
    )
    plan = create_workflow_plan(workflow, registry, now=NOW)
    approvals = {
        step.step_id: record_human_approval(
            step.plan,
            reviewer_id="reviewer-1",
            decision="approved",
            reason_code="workflow_reviewed",
            expires_at=NOW + timedelta(hours=1),
            now=NOW,
        )
        for step in plan.steps
    }
    return plan, registry, approvals


def test_durable_workflow_records_start_and_observed_completion(tmp_path):
    plan, policies, approvals = setup_plan()
    journal = DurableExecutionLedger(tmp_path / "workflow.jsonl")
    adapter = Adapter()

    report = execute_durable_workflow(plan, policies, approvals, adapter, journal, now=NOW)

    assert report.status == "succeeded"
    assert report.completed_steps == ("evaluate", "report")
    assert len(adapter.calls) == 2
    assert [event.event_type for event in journal.events] == [
        "started", "succeeded", "started", "succeeded"
    ]
    assert journal.verify()


def test_failed_action_is_persisted_and_later_steps_do_not_run(tmp_path):
    plan, policies, approvals = setup_plan()
    journal = DurableExecutionLedger(tmp_path / "workflow.jsonl")
    adapter = Adapter(results=[ActionResult(False, None, 0.1, False)])

    report = execute_durable_workflow(plan, policies, approvals, adapter, journal, now=NOW)

    assert report.status == "failed"
    assert report.failed_step == "evaluate"
    assert report.skipped_steps == ("report",)
    assert len(adapter.calls) == 1
    assert [event.event_type for event in journal.events] == ["started", "failed"]


def test_adapter_exception_remains_unknown_after_recovery(tmp_path):
    plan, policies, approvals = setup_plan()
    path = tmp_path / "workflow.jsonl"
    journal = DurableExecutionLedger(path)
    report = execute_durable_workflow(
        plan, policies, approvals, Adapter(raises=True), journal, now=NOW
    )

    assert report.status == "failed"
    assert report.failed_step == "evaluate"
    reopened = DurableExecutionLedger(path)
    recovery = inspect_durable_workflow_recovery(plan, reopened)

    assert recovery.status == "manual_review_required"
    assert recovery.automatic_resume is False
    assert [step.status for step in recovery.steps] == ["unknown", "not_started"]
    assert [event.event_type for event in reopened.events] == ["started", "interrupted"]


def test_recovery_reports_completed_workflow_without_replaying(tmp_path):
    plan, policies, approvals = setup_plan()
    path = tmp_path / "workflow.jsonl"
    journal = DurableExecutionLedger(path)
    adapter = Adapter()
    execute_durable_workflow(plan, policies, approvals, adapter, journal, now=NOW)

    recovery = inspect_durable_workflow_recovery(plan, DurableExecutionLedger(path))

    assert recovery.status == "completed"
    assert recovery.automatic_resume is False
    assert [step.status for step in recovery.steps] == ["succeeded", "succeeded"]
    assert len(adapter.calls) == 2


def test_consumed_durable_key_is_rejected_before_adapter_call(tmp_path):
    plan, policies, approvals = setup_plan()
    journal = DurableExecutionLedger(tmp_path / "workflow.jsonl")
    journal.begin(
        plan_id=plan.steps[0].plan.plan_id,
        idempotency_key=plan.steps[0].plan.idempotency_key,
    )
    adapter = Adapter()

    with pytest.raises(PermissionError, match="ya fue consumida"):
        execute_durable_workflow(plan, policies, approvals, adapter, journal, now=NOW)
    assert adapter.calls == []


def test_corrupt_journal_fails_closed_before_adapter_call(tmp_path):
    plan, policies, approvals = setup_plan()
    path = tmp_path / "workflow.jsonl"
    journal = DurableExecutionLedger(path)
    journal.begin(plan_id="foreign-plan", idempotency_key="foreign-key")
    path.write_text(
        path.read_text(encoding="utf-8").replace("foreign-plan", "tampered-plan"),
        encoding="utf-8",
    )
    adapter = Adapter()

    with pytest.raises(LedgerCorruptionError):
        execute_durable_workflow(
            plan, policies, approvals, Adapter(), DurableExecutionLedger(path), now=NOW
        )
    assert adapter.calls == []


def test_unstarted_workflow_recovery_requires_explicit_new_approval(tmp_path):
    plan, _, _ = setup_plan()
    recovery = inspect_durable_workflow_recovery(
        plan, DurableExecutionLedger(tmp_path / "empty.jsonl")
    )

    assert recovery.status == "not_started"
    assert recovery.automatic_resume is False
    assert all(step.status == "not_started" for step in recovery.steps)
    assert all("aprobación vigente" in step.recommended_action for step in recovery.steps)
