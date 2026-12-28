"""Bounded workflow planning and sequential supervised orchestration.

Workflows are dependency graphs compiled into existing dry-run plans. Every
step keeps its own policy and human approval. This module never schedules,
parallelizes, retries, or launches actions on its own.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from typing import Mapping

from core.supervised_automation import (
    ActionAdapter,
    AutomationPolicy,
    ExecutionLedger,
    ExecutionPlan,
    HumanApproval,
    PolicyRegistry,
    _valid_approval,
    _valid_plan,
    _utc,
    create_dry_run_plan,
    execute_approved_plan,
)

_MAX_WORKFLOW_STEPS = 50


def _workflow_id(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 128:
        raise ValueError(f"{label} debe ser texto de 1 a 128 caracteres.")
    if not value[0].isalnum() or any(not (c.isalnum() or c in "_.:-") for c in value):
        raise ValueError(f"{label} contiene caracteres no permitidos.")
    return value


def _digest(payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class WorkflowStep:
    step_id: str
    request: object
    policy_id: str
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _workflow_id(self.step_id, "step_id")
        _workflow_id(self.policy_id, "policy_id")
        from core.supervised_automation import ActionRequest
        if not isinstance(self.request, ActionRequest):
            raise TypeError("request debe ser ActionRequest.")
        if not isinstance(self.depends_on, tuple):
            object.__setattr__(self, "depends_on", tuple(self.depends_on))
        if any(not isinstance(item, str) or not item for item in self.depends_on):
            raise ValueError("depends_on contiene un identificador inválido.")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError("Una dependencia no puede repetirse.")
        if self.step_id in self.depends_on:
            raise ValueError("Un paso no puede depender de sí mismo.")


@dataclass(frozen=True)
class WorkflowDefinition:
    workflow_id: str
    requester_id: str
    steps: tuple[WorkflowStep, ...]

    def __post_init__(self) -> None:
        _workflow_id(self.workflow_id, "workflow_id")
        _workflow_id(self.requester_id, "requester_id")
        if not isinstance(self.steps, tuple):
            object.__setattr__(self, "steps", tuple(self.steps))
        if not self.steps or len(self.steps) > _MAX_WORKFLOW_STEPS:
            raise ValueError(f"El workflow debe contener entre 1 y {_MAX_WORKFLOW_STEPS} pasos.")
        if any(not isinstance(step, WorkflowStep) for step in self.steps):
            raise TypeError("Todos los pasos deben ser WorkflowStep.")
        ids = [step.step_id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("step_id duplicado.")
        request_ids = [step.request.request_id for step in self.steps]
        idempotency_keys = [step.request.idempotency_key for step in self.steps]
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("request_id duplicado dentro del workflow.")
        if len(idempotency_keys) != len(set(idempotency_keys)):
            raise ValueError("idempotency_key duplicada dentro del workflow.")
        if any(step.request.requester_id != self.requester_id for step in self.steps):
            raise ValueError("Todos los pasos deben pertenecer al solicitante del workflow.")
        known = set(ids)
        for step in self.steps:
            if any(dep not in known for dep in step.depends_on):
                raise ValueError(f"El paso {step.step_id} referencia una dependencia inexistente.")
        self.topological_order()

    def topological_order(self) -> tuple[WorkflowStep, ...]:
        """Return a deterministic order; reject dependency cycles."""
        by_id = {step.step_id: step for step in self.steps}
        remaining = {step.step_id: set(step.depends_on) for step in self.steps}
        ordered: list[WorkflowStep] = []
        while remaining:
            ready = sorted(key for key, deps in remaining.items() if not deps)
            if not ready:
                raise ValueError("El workflow contiene un ciclo de dependencias.")
            for step_id in ready:
                ordered.append(by_id[step_id])
                remaining.pop(step_id)
            for deps in remaining.values():
                deps.difference_update(ready)
        return tuple(ordered)


@dataclass(frozen=True)
class PlannedWorkflowStep:
    step_id: str
    depends_on: tuple[str, ...]
    plan: ExecutionPlan


@dataclass(frozen=True)
class WorkflowPlan:
    workflow_id: str
    requester_id: str
    created_at: datetime
    steps: tuple[PlannedWorkflowStep, ...]
    workflow_hash: str


def _workflow_payload(plan: WorkflowPlan) -> dict[str, object]:
    return {
        "schema": "supervised_workflow_plan_v1",
        "workflow_id": plan.workflow_id,
        "requester_id": plan.requester_id,
        "created_at": _utc(plan.created_at, "created_at").isoformat(),
        "steps": [
            {
                "step_id": step.step_id,
                "depends_on": list(step.depends_on),
                "plan_id": step.plan.plan_id,
                "plan_hash": step.plan.plan_hash,
                "policy_id": step.plan.policy_id,
            }
            for step in plan.steps
        ],
    }


def _valid_workflow_plan(plan: WorkflowPlan) -> bool:
    try:
        _workflow_id(plan.workflow_id, "workflow_id")
        _workflow_id(plan.requester_id, "requester_id")
        if not plan.steps or len(plan.steps) > _MAX_WORKFLOW_STEPS:
            return False
        ids = [step.step_id for step in plan.steps]
        if len(ids) != len(set(ids)):
            return False
        known: set[str] = set()
        for step in plan.steps:
            _workflow_id(step.step_id, "step_id")
            if any(dep not in ids or dep not in known for dep in step.depends_on):
                return False
            if not _valid_plan(step.plan) or step.plan.requester_id != plan.requester_id:
                return False
            known.add(step.step_id)
        return _digest(_workflow_payload(plan)) == plan.workflow_hash
    except (AttributeError, TypeError, ValueError):
        return False


def create_workflow_plan(
    workflow: WorkflowDefinition,
    policies: PolicyRegistry,
    *,
    now: datetime | None = None,
) -> WorkflowPlan:
    """Compile a validated dependency graph into policy-checked dry-run plans."""
    if not isinstance(workflow, WorkflowDefinition):
        raise TypeError("workflow debe ser WorkflowDefinition.")
    if not isinstance(policies, PolicyRegistry):
        raise TypeError("policies debe ser PolicyRegistry.")
    created = _utc(now or datetime.now(timezone.utc), "now")
    planned: list[PlannedWorkflowStep] = []
    for step in workflow.topological_order():
        policy = policies.get(step.policy_id)
        plan = create_dry_run_plan(step.request, policy, now=created)
        planned.append(PlannedWorkflowStep(step.step_id, step.depends_on, plan))
    provisional = WorkflowPlan(
        workflow_id=workflow.workflow_id,
        requester_id=workflow.requester_id,
        created_at=created,
        steps=tuple(planned),
        workflow_hash="",
    )
    return WorkflowPlan(
        workflow_id=provisional.workflow_id,
        requester_id=provisional.requester_id,
        created_at=provisional.created_at,
        steps=provisional.steps,
        workflow_hash=_digest(_workflow_payload(provisional)),
    )


@dataclass(frozen=True)
class WorkflowExecutionReport:
    workflow_id: str
    status: str
    completed_steps: tuple[str, ...]
    failed_step: str | None
    skipped_steps: tuple[str, ...]
    records: tuple[Mapping[str, object], ...]
    failure_type: str | None = None


def execute_workflow(
    plan: WorkflowPlan,
    policies: PolicyRegistry,
    approvals: Mapping[str, HumanApproval],
    adapter: ActionAdapter,
    ledger: ExecutionLedger,
    *,
    now: datetime | None = None,
) -> WorkflowExecutionReport:
    """Execute sequentially after preflighting every required approval.

    The first unsuccessful action stops the workflow. No retries, parallel
    execution, scheduling, or implicit rollback are performed.
    """
    if not isinstance(plan, WorkflowPlan) or not _valid_workflow_plan(plan):
        raise PermissionError("El plan del workflow no supera la verificación de integridad.")
    if not isinstance(policies, PolicyRegistry):
        raise TypeError("policies debe ser PolicyRegistry.")
    if not isinstance(approvals, Mapping):
        raise TypeError("approvals debe ser un mapping por step_id.")
    if not isinstance(ledger, ExecutionLedger):
        raise TypeError("ledger debe ser ExecutionLedger.")
    current = _utc(now or datetime.now(timezone.utc), "now")
    by_id = {step.step_id: step for step in plan.steps}
    if set(approvals) - set(by_id):
        raise ValueError("Se proporcionaron aprobaciones para pasos desconocidos.")

    # Preflight all policies, approvals and ledger limits before the first adapter call.
    if not callable(getattr(adapter, "execute", None)):
        raise TypeError("adapter debe implementar execute.")
    selected_policies: dict[str, AutomationPolicy] = {}
    for step in plan.steps:
        policy = policies.get(step.plan.policy_id)
        if not policy.enabled or step.plan.action not in policy.allowed_actions:
            raise PermissionError(f"El paso {step.step_id} ya no cumple la política.")
        risk_order = ("low", "medium", "high", "critical")
        if step.plan.risk not in risk_order:
            raise PermissionError(f"El paso {step.step_id} tiene un riesgo inválido.")
        if risk_order.index(step.plan.risk) > risk_order.index(policy.maximum_risk):
            raise PermissionError(f"El riesgo del paso {step.step_id} supera la política vigente.")
        if step.plan.idempotency_key in ledger.completed_keys:
            raise PermissionError(f"La clave de idempotencia del paso {step.step_id} ya fue consumida.")
        if ledger.execution_counts.get(step.plan.plan_id, 0) >= policy.maximum_executions:
            raise PermissionError(f"El paso {step.step_id} alcanzó su máximo de ejecuciones.")
        selected_policies[step.step_id] = policy
        if policy.require_human_approval:
            approval = approvals.get(step.step_id)
            if not isinstance(approval, HumanApproval) or not _valid_approval(approval):
                raise PermissionError(f"El paso {step.step_id} requiere aprobación válida.")
            if approval.plan_id != step.plan.plan_id or approval.plan_hash != step.plan.plan_hash:
                raise PermissionError(f"La aprobación del paso {step.step_id} no coincide con su plan.")
            if approval.reviewer_id == plan.requester_id:
                raise PermissionError(f"El solicitante no puede aprobar el paso {step.step_id}.")
            if approval.decision != "approved" or current >= approval.expires_at:
                raise PermissionError(f"La aprobación del paso {step.step_id} fue rechazada o expiró.")

    completed: list[str] = []
    records: list[Mapping[str, object]] = []
    ordered_ids = [step.step_id for step in plan.steps]
    for index, step in enumerate(plan.steps):
        policy = selected_policies[step.step_id]
        try:
            record = execute_approved_plan(
                step.plan,
                policy,
                approvals.get(step.step_id),
                adapter,
                ledger,
                now=current,
            )
        except Exception as exc:
            return WorkflowExecutionReport(
                workflow_id=plan.workflow_id,
                status="failed",
                completed_steps=tuple(completed),
                failed_step=step.step_id,
                skipped_steps=tuple(ordered_ids[index + 1:]),
                records=tuple(records),
                failure_type=type(exc).__name__,
            )
        records.append(dict(record))
        if record.get("success") is not True:
            return WorkflowExecutionReport(
                workflow_id=plan.workflow_id,
                status="failed",
                completed_steps=tuple(completed),
                failed_step=step.step_id,
                skipped_steps=tuple(ordered_ids[index + 1:]),
                records=tuple(records),
                failure_type="ActionUnsuccessful",
            )
        completed.append(step.step_id)

    return WorkflowExecutionReport(
        workflow_id=plan.workflow_id,
        status="succeeded",
        completed_steps=tuple(completed),
        failed_step=None,
        skipped_steps=(),
        records=tuple(records),
    )
