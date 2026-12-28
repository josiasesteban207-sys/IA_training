from datetime import datetime, timedelta, timezone

import pytest

from core.supervised_automation import (
    ActionRequest, ActionResult, AutomationPolicy, ExecutionLedger,
    PolicyRegistry, record_human_approval,
)
from core.automation_workflows import (
    WorkflowDefinition, WorkflowStep, create_workflow_plan, execute_workflow,
)


NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)


class FakeAdapter:
    def __init__(self, results=None):
        self.calls = []
        self.results = list(results or [])

    def execute(self, action, parameters, *, idempotency_key):
        self.calls.append((action, dict(parameters), idempotency_key))
        if self.results:
            return self.results.pop(0)
        return ActionResult(True, "artifact:ok", 0.2, False)

    def rollback(self, action, parameters, *, idempotency_key):
        return True


def make_policy(**overrides):
    values = {
        "policy_id": "policy-main",
        "allowed_actions": frozenset({"run_evaluation", "export_report"}),
        "maximum_risk": "medium",
        "maximum_runtime_seconds": 10,
        "maximum_executions": 1,
    }
    values.update(overrides)
    return AutomationPolicy(**values)


def make_request(request_id, action="run_evaluation", key=None, requester="operator-1", risk="low"):
    return ActionRequest(
        request_id=request_id,
        requester_id=requester,
        action=action,
        parameters={"dataset": "ds-v1"},
        risk=risk,
        idempotency_key=key or f"idem-{request_id}",
    )


def make_workflow():
    # Deliberately declared out of dependency order.
    return WorkflowDefinition(
        workflow_id="workflow-1",
        requester_id="operator-1",
        steps=(
            WorkflowStep("publish-report", make_request("req-3", "export_report"), "policy-main", ("evaluate",)),
            WorkflowStep("evaluate", make_request("req-1"), "policy-main"),
            WorkflowStep("prepare", make_request("req-2"), "policy-main", ("evaluate",)),
        ),
    )


def make_registry(selected_policy=None):
    registry = PolicyRegistry()
    registry.register(selected_policy or make_policy())
    return registry


def make_approvals(plan):
    return {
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


def test_workflow_orders_steps_by_dependencies_deterministically():
    workflow = make_workflow()
    assert [step.step_id for step in workflow.topological_order()] == [
        "evaluate", "prepare", "publish-report"
    ]


def test_workflow_rejects_duplicate_step_ids_and_unknown_dependencies():
    request = make_request("req-1")
    with pytest.raises(ValueError, match="step_id duplicado"):
        WorkflowDefinition(
            "workflow-1", "operator-1",
            (WorkflowStep("same", request, "policy-main"),
             WorkflowStep("same", make_request("req-2"), "policy-main")),
        )
    with pytest.raises(ValueError, match="dependencia inexistente"):
        WorkflowDefinition(
            "workflow-2", "operator-1",
            (WorkflowStep("one", request, "policy-main", ("missing",)),),
        )


def test_workflow_rejects_cycles():
    with pytest.raises(ValueError, match="ciclo"):
        WorkflowDefinition(
            "workflow-cycle", "operator-1",
            (
                WorkflowStep("a", make_request("req-a"), "policy-main", ("b",)),
                WorkflowStep("b", make_request("req-b"), "policy-main", ("a",)),
            ),
        )


def test_workflow_rejects_duplicate_idempotency_keys_and_foreign_requester():
    with pytest.raises(ValueError, match="idempotency_key duplicada"):
        WorkflowDefinition(
            "workflow-dup", "operator-1",
            (
                WorkflowStep("a", make_request("req-a", key="same"), "policy-main"),
                WorkflowStep("b", make_request("req-b", key="same"), "policy-main"),
            ),
        )
    with pytest.raises(ValueError, match="solicitante"):
        WorkflowDefinition(
            "workflow-foreign", "operator-1",
            (WorkflowStep("a", make_request("req-a", requester="someone-else"), "policy-main"),),
        )


def test_workflow_plan_compiles_existing_policy_checked_dry_runs():
    workflow = make_workflow()
    plan = create_workflow_plan(workflow, make_registry(), now=NOW)
    assert [step.step_id for step in plan.steps] == ["evaluate", "prepare", "publish-report"]
    assert all(len(step.plan.plan_hash) == 64 for step in plan.steps)
    assert len(plan.workflow_hash) == 64


def test_workflow_plan_fails_closed_when_any_step_is_not_allowed():
    workflow = WorkflowDefinition(
        "workflow-denied", "operator-1",
        (
            WorkflowStep("first", make_request("req-1"), "policy-main"),
            WorkflowStep("second", make_request("req-2", "delete_everything"), "policy-main"),
        ),
    )
    with pytest.raises(PermissionError):
        create_workflow_plan(workflow, make_registry(), now=NOW)


def test_workflow_execution_preflights_all_approvals_before_adapter_calls():
    plan = create_workflow_plan(make_workflow(), make_registry(), now=NOW)
    approvals = make_approvals(plan)
    approvals.pop("publish-report")
    adapter = FakeAdapter()
    with pytest.raises(PermissionError, match="requiere aprobación"):
        execute_workflow(plan, make_registry(), approvals, adapter, ExecutionLedger(), now=NOW)
    assert adapter.calls == []


def test_workflow_execution_runs_sequentially_after_all_approvals():
    plan = create_workflow_plan(make_workflow(), make_registry(), now=NOW)
    report = execute_workflow(
        plan, make_registry(), make_approvals(plan),
        FakeAdapter(), ExecutionLedger(), now=NOW,
    )
    assert report.status == "succeeded"
    assert report.completed_steps == ("evaluate", "prepare", "publish-report")
    assert report.failed_step is None
    assert len(report.records) == 3


def test_workflow_stops_after_first_unsuccessful_action():
    plan = create_workflow_plan(make_workflow(), make_registry(), now=NOW)
    adapter = FakeAdapter([
        ActionResult(True, "artifact:first", 0.1, False),
        ActionResult(False, None, 0.1, False),
    ])
    report = execute_workflow(
        plan, make_registry(), make_approvals(plan),
        adapter, ExecutionLedger(), now=NOW,
    )
    assert report.status == "failed"
    assert report.completed_steps == ("evaluate",)
    assert report.failed_step == "prepare"
    assert report.skipped_steps == ("publish-report",)
    assert len(adapter.calls) == 2


def test_workflow_rejects_mutated_plan_before_execution():
    plan = create_workflow_plan(make_workflow(), make_registry(), now=NOW)
    approvals = make_approvals(plan)
    plan.steps[0].plan.parameters["dataset"] = "tampered"
    adapter = FakeAdapter()
    with pytest.raises(PermissionError, match="integridad"):
        execute_workflow(plan, make_registry(), approvals, adapter, ExecutionLedger(), now=NOW)
    assert adapter.calls == []


def test_workflow_rejects_approval_for_wrong_step_plan():
    plan = create_workflow_plan(make_workflow(), make_registry(), now=NOW)
    approvals = make_approvals(plan)
    approvals["prepare"] = approvals["evaluate"]
    adapter = FakeAdapter()
    with pytest.raises(PermissionError, match="no coincide"):
        execute_workflow(plan, make_registry(), approvals, adapter, ExecutionLedger(), now=NOW)
    assert adapter.calls == []


def test_workflow_enforces_policy_risk_before_any_execution():
    selected = make_policy(maximum_risk="high")
    workflow = WorkflowDefinition(
        "workflow-risk", "operator-1",
        (
            WorkflowStep("first", make_request("req-1"), "policy-main"),
            WorkflowStep("second", make_request("req-2", risk="high"), "policy-main"),
        ),
    )
    registry = make_registry(selected)
    plan = create_workflow_plan(workflow, registry, now=NOW)
    # Simulate a policy tightened after planning.
    tighter = make_registry(make_policy(maximum_risk="low"))
    adapter = FakeAdapter()
    with pytest.raises(PermissionError):
        execute_workflow(plan, tighter, make_approvals(plan), adapter, ExecutionLedger(), now=NOW)
    assert adapter.calls == []
