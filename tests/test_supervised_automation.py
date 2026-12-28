from datetime import datetime, timedelta, timezone

import pytest

from core.supervised_automation import (
    ActionRequest, ActionResult, AutomationPolicy, ExecutionLedger,
    create_dry_run_plan, execute_approved_plan, record_human_approval,
    rollback_execution, PolicyRegistry,
)


NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)


class FakeAdapter:
    def __init__(self, result=None):
        self.calls = []
        self.rollbacks = []
        self.result = result or ActionResult(True, "artifact:123", 1.5, True)

    def execute(self, action, parameters, *, idempotency_key):
        self.calls.append((action, dict(parameters), idempotency_key))
        return self.result

    def rollback(self, action, parameters, *, idempotency_key):
        self.rollbacks.append((action, dict(parameters), idempotency_key))
        return True


def policy(**overrides):
    values = {
        "policy_id": "policy-main",
        "allowed_actions": frozenset({"run_evaluation", "export_report"}),
        "maximum_risk": "medium",
        "maximum_runtime_seconds": 30,
        "maximum_executions": 1,
        "allow_rollback": True,
    }
    values.update(overrides)
    return AutomationPolicy(**values)


def request(**overrides):
    values = {
        "request_id": "request-1",
        "requester_id": "operator-1",
        "action": "run_evaluation",
        "parameters": {"dataset": "ds-v1", "repeat": 2},
        "risk": "low",
        "idempotency_key": "idem-1",
    }
    values.update(overrides)
    return ActionRequest(**values)


def plan_and_approval():
    selected_policy = policy()
    plan = create_dry_run_plan(request(), selected_policy, now=NOW)
    approval = record_human_approval(
        plan, reviewer_id="reviewer-1", decision="approved",
        reason_code="meets_policy", expires_at=NOW + timedelta(hours=1), now=NOW,
    )
    return selected_policy, plan, approval


def test_registry_rejects_duplicate_policy_ids():
    registry = PolicyRegistry()
    registry.register(policy())
    with pytest.raises(ValueError, match="ya está registrado"):
        registry.register(policy())


def test_policy_rejects_empty_actions_and_invalid_limits():
    with pytest.raises(ValueError):
        policy(allowed_actions=frozenset())
    with pytest.raises(ValueError):
        policy(maximum_runtime_seconds=0)


def test_dry_run_validates_allowlist_and_does_not_execute():
    selected_policy = policy()
    adapter = FakeAdapter()
    with pytest.raises(PermissionError):
        create_dry_run_plan(request(action="delete_everything"), selected_policy, now=NOW)
    assert adapter.calls == []
    plan = create_dry_run_plan(request(), selected_policy, now=NOW)
    assert plan.action == "run_evaluation"
    assert len(plan.plan_hash) == 64


def test_dry_run_rejects_risk_above_policy():
    with pytest.raises(PermissionError, match="riesgo"):
        create_dry_run_plan(request(risk="high"), policy(), now=NOW)


def test_request_rejects_complex_or_nonfinite_parameters():
    with pytest.raises(ValueError):
        request(parameters={"nested": {"shell": "not-allowed"}})
    with pytest.raises(ValueError):
        request(parameters={"threshold": float("nan")})


def test_requester_cannot_approve_own_plan():
    selected_policy = policy()
    plan = create_dry_run_plan(request(), selected_policy, now=NOW)
    with pytest.raises(PermissionError, match="propia"):
        record_human_approval(
            plan, reviewer_id="operator-1", decision="approved",
            reason_code="meets_policy", expires_at=NOW + timedelta(hours=1), now=NOW,
        )


def test_approval_requires_expiry_within_seven_days():
    plan = create_dry_run_plan(request(), policy(), now=NOW)
    with pytest.raises(ValueError):
        record_human_approval(
            plan, reviewer_id="reviewer-1", decision="approved",
            reason_code="meets_policy", expires_at=NOW + timedelta(days=8), now=NOW,
        )


def test_execution_requires_matching_approval_and_is_idempotent():
    selected_policy, plan, approval = plan_and_approval()
    adapter, ledger = FakeAdapter(), ExecutionLedger()
    with pytest.raises(PermissionError):
        execute_approved_plan(plan, selected_policy, None, adapter, ledger, now=NOW)
    record = execute_approved_plan(plan, selected_policy, approval, adapter, ledger, now=NOW)
    assert record["success"] is True
    assert record["approval_id"] == approval.approval_id
    assert len(adapter.calls) == 1
    with pytest.raises(ValueError, match="idempotencia"):
        execute_approved_plan(plan, selected_policy, approval, adapter, ledger, now=NOW)


def test_execution_rejects_expired_or_mismatched_approval():
    selected_policy, plan, approval = plan_and_approval()
    adapter, ledger = FakeAdapter(), ExecutionLedger()
    with pytest.raises(PermissionError, match="expiró"):
        execute_approved_plan(
            plan, selected_policy, approval, adapter, ledger,
            now=NOW + timedelta(hours=2),
        )
    other_plan = create_dry_run_plan(
        request(request_id="request-2", idempotency_key="idem-2"),
        selected_policy, now=NOW,
    )
    with pytest.raises(PermissionError, match="corresponde"):
        execute_approved_plan(other_plan, selected_policy, approval, adapter, ledger, now=NOW)


def test_execution_rechecks_policy_and_runtime_limit():
    selected_policy, plan, approval = plan_and_approval()
    adapter = FakeAdapter(ActionResult(True, None, 31, False))
    with pytest.raises(TimeoutError):
        execute_approved_plan(plan, selected_policy, approval, adapter, ExecutionLedger(), now=NOW)
    disabled = policy(enabled=False)
    with pytest.raises(PermissionError):
        execute_approved_plan(plan, disabled, approval, FakeAdapter(), ExecutionLedger(), now=NOW)


def test_failed_execution_is_recorded_but_not_marked_completed():
    selected_policy, plan, approval = plan_and_approval()
    adapter = FakeAdapter(ActionResult(False, None, 0.5, False))
    ledger = ExecutionLedger()
    record = execute_approved_plan(plan, selected_policy, approval, adapter, ledger, now=NOW)
    assert record["success"] is False
    assert plan.idempotency_key not in ledger.completed_keys
    assert len(ledger.records) == 1


def test_rollback_requires_successful_reversible_execution_record():
    selected_policy, plan, approval = plan_and_approval()
    adapter, ledger = FakeAdapter(), ExecutionLedger()
    record = execute_approved_plan(
        plan, selected_policy, approval, adapter, ledger, now=NOW,
    )
    assert rollback_execution(
        plan, selected_policy, adapter, record, ledger,
        idempotency_key="idem-rollback",
    ) is True
    assert len(adapter.rollbacks) == 1
    with pytest.raises(ValueError, match="rollback"):
        rollback_execution(
            plan, selected_policy, adapter, record, ledger,
            idempotency_key="idem-rollback",
        )
    with pytest.raises(PermissionError):
        rollback_execution(
            plan, policy(allow_rollback=False), adapter, record, ledger,
            idempotency_key="idem-rollback",
        )
    invalid = dict(record, rollback_available=False)
    with pytest.raises(PermissionError):
        rollback_execution(
            plan, selected_policy, adapter, invalid, ledger,
            idempotency_key="idem-rollback-2",
        )


def test_policy_can_disable_human_approval_only_explicitly():
    selected_policy = policy(require_human_approval=False)
    plan = create_dry_run_plan(request(), selected_policy, now=NOW)
    record = execute_approved_plan(
        plan, selected_policy, None, FakeAdapter(), ExecutionLedger(), now=NOW,
    )
    assert record["success"] is True
    assert record["approval_id"] is None


def test_execution_rejects_mutated_plan_parameters():
    selected_policy, plan, approval = plan_and_approval()
    plan.parameters["dataset"] = "tampered"
    with pytest.raises(PermissionError, match="integridad"):
        execute_approved_plan(
            plan, selected_policy, approval, FakeAdapter(), ExecutionLedger(), now=NOW,
        )


def test_execution_rejects_forged_approval_fields():
    from dataclasses import replace

    selected_policy, plan, approval = plan_and_approval()
    forged = replace(approval, decision="rejected")
    with pytest.raises(PermissionError, match="integridad"):
        execute_approved_plan(
            plan, selected_policy, forged, FakeAdapter(), ExecutionLedger(), now=NOW,
        )



def test_policy_freezes_mutable_action_collection_and_validates_flags():
    actions = {"run_evaluation"}
    selected = policy(allowed_actions=actions)
    actions.add("delete_everything")
    assert selected.allowed_actions == frozenset({"run_evaluation"})
    with pytest.raises(TypeError):
        policy(enabled=1)


def test_action_result_rejects_non_boolean_flags_and_invalid_duration():
    with pytest.raises(TypeError):
        ActionResult("yes", None, 1.0, True)
    with pytest.raises(ValueError):
        ActionResult(True, None, float("nan"), False)


def test_rollback_rejects_record_from_another_policy():
    selected_policy, plan, approval = plan_and_approval()
    adapter, ledger = FakeAdapter(), ExecutionLedger()
    record = execute_approved_plan(plan, selected_policy, approval, adapter, ledger, now=NOW)
    wrong_policy = policy(policy_id="other-policy")
    with pytest.raises(PermissionError):
        rollback_execution(
            plan, wrong_policy, adapter, record, ledger,
            idempotency_key="rollback-other",
        )
