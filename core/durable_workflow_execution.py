"""Durable coordination for supervised DAG workflows.

This layer journals each step before its adapter side effect and records only
observed ActionResult outcomes. It never resumes or retries a workflow.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from core.automation_workflows import (
    WorkflowExecutionReport,
    WorkflowPlan,
    _valid_workflow_plan,
    execute_workflow,
)
from core.durable_execution_ledger import DurableExecutionLedger, RecoveryItem
from core.supervised_automation import (
    ActionAdapter,
    ActionResult,
    ExecutionLedger,
    HumanApproval,
    PolicyRegistry,
)


@dataclass(frozen=True)
class WorkflowRecoveryStep:
    step_id: str
    plan_id: str
    status: str
    last_event_hash: str | None
    recommended_action: str


@dataclass(frozen=True)
class WorkflowRecoveryReport:
    workflow_id: str
    workflow_hash: str
    status: str
    steps: tuple[WorkflowRecoveryStep, ...]
    automatic_resume: bool = False


def _ensure_journal_file(journal: DurableExecutionLedger) -> None:
    """Allow a brand-new, empty journal to pass replay verification."""
    if not journal.path.exists():
        journal.path.touch()


class _JournaledAdapter:
    """Adapter decorator that brackets each external call with durable events."""

    def __init__(
        self,
        delegate: ActionAdapter,
        journal: DurableExecutionLedger,
        step_by_key: Mapping[str, tuple[str, str]],
        approval_by_step: Mapping[str, HumanApproval],
    ) -> None:
        self._delegate = delegate
        self._journal = journal
        self._step_by_key = step_by_key
        self._approval_by_step = approval_by_step

    def execute(self, action, parameters, *, idempotency_key):
        step = self._step_by_key.get(idempotency_key)
        if step is None:
            raise PermissionError("El adaptador recibió una clave fuera del workflow.")
        step_id, plan_id = step
        approval = self._approval_by_step.get(step_id)
        self._journal.begin(
            plan_id=plan_id,
            idempotency_key=idempotency_key,
            approval_id=approval.approval_id if approval is not None else None,
        )
        # If the delegate raises or returns an invalid result, leave the durable
        # start open. Recovery will classify it as unknown, never as retryable.
        result = self._delegate.execute(
            action, parameters, idempotency_key=idempotency_key
        )
        if isinstance(result, ActionResult):
            self._journal.finish(
                plan_id=plan_id,
                idempotency_key=idempotency_key,
                success=result.success,
                result_reference=result.output_reference,
            )
        return result

    def rollback(self, action, parameters, *, idempotency_key):
        rollback = getattr(self._delegate, "rollback", None)
        if not callable(rollback):
            raise TypeError("El adaptador delegado no implementa rollback.")
        return rollback(action, parameters, idempotency_key=idempotency_key)


def execute_durable_workflow(
    plan: WorkflowPlan,
    policies: PolicyRegistry,
    approvals: Mapping[str, HumanApproval],
    adapter: ActionAdapter,
    journal: DurableExecutionLedger,
    *,
    execution_ledger: ExecutionLedger | None = None,
    now=None,
) -> WorkflowExecutionReport:
    """Execute a workflow with durable per-step intent and observed outcomes.

    All normal workflow policy and approval checks run before the first adapter
    call. A key found anywhere in the journal is permanently consumed. A
    delegate exception leaves an open start that recovery will mark unknown.
    """
    if not isinstance(plan, WorkflowPlan) or not _valid_workflow_plan(plan):
        raise PermissionError("El plan del workflow no supera la verificación de integridad.")
    if not isinstance(journal, DurableExecutionLedger):
        raise TypeError("journal debe ser DurableExecutionLedger.")
    if not isinstance(policies, PolicyRegistry):
        raise TypeError("policies debe ser PolicyRegistry.")
    if not isinstance(approvals, Mapping):
        raise TypeError("approvals debe ser un mapping por step_id.")
    if not callable(getattr(adapter, "execute", None)):
        raise TypeError("adapter debe implementar execute.")
    if execution_ledger is not None and not isinstance(execution_ledger, ExecutionLedger):
        raise TypeError("execution_ledger debe ser ExecutionLedger o None.")

    _ensure_journal_file(journal)
    journal.verify()
    consumed = {
        event.payload.get("idempotency_key")
        for event in journal.events
        if isinstance(event.payload.get("idempotency_key"), str)
    }
    steps_by_key: dict[str, tuple[str, str]] = {}
    for step in plan.steps:
        key = step.plan.idempotency_key
        if key in consumed:
            raise PermissionError(
                f"La clave durable del paso {step.step_id} ya fue consumida."
            )
        steps_by_key[key] = (step.step_id, step.plan.plan_id)

    journaled_adapter = _JournaledAdapter(
        adapter, journal, steps_by_key, approvals
    )
    return execute_workflow(
        plan,
        policies,
        approvals,
        journaled_adapter,
        execution_ledger or ExecutionLedger(),
        now=now,
    )


def inspect_durable_workflow_recovery(
    plan: WorkflowPlan,
    journal: DurableExecutionLedger,
) -> WorkflowRecoveryReport:
    """Reconcile durable step states without resuming any external action.

    Pending starts are converted to unknown by the journal's recovery method.
    Steps with no journal entry remain not_started and still require fresh
    policy and approval checks before a separately initiated execution.
    """
    if not isinstance(plan, WorkflowPlan) or not _valid_workflow_plan(plan):
        raise PermissionError("El plan del workflow no supera la verificación de integridad.")
    if not isinstance(journal, DurableExecutionLedger):
        raise TypeError("journal debe ser DurableExecutionLedger.")

    _ensure_journal_file(journal)
    journal.verify()
    recovered = journal.recover()
    by_key: dict[str, RecoveryItem] = {
        item.idempotency_key: item for item in recovered
    }
    step_reports: list[WorkflowRecoveryStep] = []
    statuses: list[str] = []

    for step in plan.steps:
        item = by_key.get(step.plan.idempotency_key)
        if item is None:
            status = "not_started"
            event_hash = None
            recommendation = (
                "Revalidar la política y obtener aprobación vigente antes "
                "de iniciar una nueva ejecución explícita."
            )
        elif item.plan_id != step.plan.plan_id:
            raise PermissionError("El journal contiene una asociación de plan inconsistente.")
        else:
            status = item.status
            event_hash = item.last_event_hash
            recommendation = {
                "succeeded": "Conservar el resultado; no repetir este paso.",
                "failed": (
                    "Revisar el resultado externo y crear un plan nuevo con "
                    "aprobación nueva si procede."
                ),
                "unknown": (
                    "Conciliar manualmente el sistema externo. No reintentar "
                    "ni reutilizar la clave de idempotencia."
                ),
            }.get(status, "Detener y solicitar revisión humana.")
        statuses.append(status)
        step_reports.append(WorkflowRecoveryStep(
            step_id=step.step_id,
            plan_id=step.plan.plan_id,
            status=status,
            last_event_hash=event_hash,
            recommended_action=recommendation,
        ))

    if statuses and all(status == "succeeded" for status in statuses):
        workflow_status = "completed"
    elif any(status in {"unknown", "failed"} for status in statuses):
        workflow_status = "manual_review_required"
    elif any(status == "succeeded" for status in statuses):
        workflow_status = "partial"
    else:
        workflow_status = "not_started"

    return WorkflowRecoveryReport(
        workflow_id=plan.workflow_id,
        workflow_hash=plan.workflow_hash,
        status=workflow_status,
        steps=tuple(step_reports),
        automatic_resume=False,
    )
