"""Policy-bounded supervised automation with dry-run and explicit human approval.

This module never launches commands or performs network operations. Real actions
are delegated to an explicitly injected adapter after policy and approval checks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import math
import re
from typing import Any, Mapping, Protocol
from uuid import uuid4


_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")
_ACTION = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")
_RISK_ORDER = ("low", "medium", "high", "critical")
_APPROVAL = {"approved", "rejected"}


def _id(value: object, label: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{label} debe ser un identificador válido.")
    return value


def _utc(value: datetime, label: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} debe incluir zona horaria.")
    return value.astimezone(timezone.utc)


def _canonical_hash(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(value), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _safe_parameters(parameters: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(parameters, Mapping):
        raise TypeError("parameters debe ser un mapping.")
    if len(parameters) > 32:
        raise ValueError("Una acción admite como máximo 32 parámetros.")
    result: dict[str, object] = {}
    for key, value in parameters.items():
        if not isinstance(key, str) or not _ACTION.fullmatch(key):
            raise ValueError("Cada parámetro debe tener un nombre controlado.")
        if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
            if isinstance(value, str) and len(value) > 256:
                raise ValueError("Los parámetros de texto no pueden superar 256 caracteres.")
            result[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            result[key] = value
        else:
            raise ValueError("Los parámetros solo admiten escalares JSON finitos.")
    return result


@dataclass(frozen=True)
class AutomationPolicy:
    """Immutable allowlist and resource/risk boundary for one action family."""
    policy_id: str
    allowed_actions: frozenset[str]
    maximum_risk: str = "low"
    require_human_approval: bool = True
    maximum_runtime_seconds: int = 300
    maximum_executions: int = 1
    allow_rollback: bool = False
    enabled: bool = True

    def __post_init__(self) -> None:
        _id(self.policy_id, "policy_id")
        if not isinstance(self.allowed_actions, (set, frozenset, list, tuple)):
            raise TypeError("allowed_actions debe ser una colección de acciones.")
        actions = frozenset(self.allowed_actions)
        object.__setattr__(self, "allowed_actions", actions)
        if not actions:
            raise ValueError("La política debe permitir al menos una acción.")
        if any(not isinstance(item, str) or not _ACTION.fullmatch(item) for item in actions):
            raise ValueError("allowed_actions contiene una acción inválida.")
        if self.maximum_risk not in _RISK_ORDER:
            raise ValueError("maximum_risk no reconocido.")
        for flag in ("require_human_approval", "allow_rollback", "enabled"):
            if not isinstance(getattr(self, flag), bool):
                raise TypeError(f"{flag} debe ser booleano.")
        if isinstance(self.maximum_runtime_seconds, bool) or not isinstance(self.maximum_runtime_seconds, int) or self.maximum_runtime_seconds < 1:
            raise ValueError("maximum_runtime_seconds debe ser un entero positivo.")
        if isinstance(self.maximum_executions, bool) or not isinstance(self.maximum_executions, int) or self.maximum_executions < 1:
            raise ValueError("maximum_executions debe ser un entero positivo.")


class PolicyRegistry:
    """In-memory registry; duplicate IDs are rejected rather than overwritten."""
    def __init__(self) -> None:
        self._policies: dict[str, AutomationPolicy] = {}

    def register(self, policy: AutomationPolicy) -> AutomationPolicy:
        if not isinstance(policy, AutomationPolicy):
            raise TypeError("policy debe ser AutomationPolicy.")
        if policy.policy_id in self._policies:
            raise ValueError("policy_id ya está registrado.")
        self._policies[policy.policy_id] = policy
        return policy

    def get(self, policy_id: str) -> AutomationPolicy:
        _id(policy_id, "policy_id")
        try:
            return self._policies[policy_id]
        except KeyError as exc:
            raise KeyError("Política no registrada.") from exc

    def list_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._policies))


@dataclass(frozen=True)
class ActionRequest:
    request_id: str
    requester_id: str
    action: str
    parameters: Mapping[str, object]
    risk: str = "low"
    idempotency_key: str = ""

    def __post_init__(self) -> None:
        _id(self.request_id, "request_id")
        _id(self.requester_id, "requester_id")
        if not isinstance(self.action, str) or not _ACTION.fullmatch(self.action):
            raise ValueError("action debe ser un identificador de acción válido.")
        if self.risk not in _RISK_ORDER:
            raise ValueError("risk no reconocido.")
        _id(self.idempotency_key, "idempotency_key")
        object.__setattr__(self, "parameters", _safe_parameters(self.parameters))


def _plan_payload(plan: "ExecutionPlan") -> dict[str, Any]:
    return {
        "schema": "supervised_execution_plan_v1",
        "plan_id": plan.plan_id, "policy_id": plan.policy_id,
        "request_id": plan.request_id, "requester_id": plan.requester_id,
        "action": plan.action, "parameters": _safe_parameters(plan.parameters),
        "risk": plan.risk, "idempotency_key": plan.idempotency_key,
        "created_at": _utc(plan.created_at, "created_at").isoformat(),
        "dry_run": True,
    }


def _valid_plan(plan: "ExecutionPlan") -> bool:
    try:
        for value, label in (
            (plan.plan_id, "plan_id"), (plan.policy_id, "policy_id"),
            (plan.request_id, "request_id"), (plan.requester_id, "requester_id"),
            (plan.idempotency_key, "idempotency_key"),
        ):
            _id(value, label)
        if not isinstance(plan.action, str) or not _ACTION.fullmatch(plan.action):
            return False
        if plan.risk not in _RISK_ORDER:
            return False
        return hmac.compare_digest(plan.plan_hash, _canonical_hash(_plan_payload(plan)))
    except (TypeError, ValueError):
        return False


def _approval_payload(approval: "HumanApproval") -> dict[str, Any]:
    return {
        "schema": "supervised_human_approval_v1",
        "approval_id": approval.approval_id, "plan_id": approval.plan_id,
        "plan_hash": approval.plan_hash, "reviewer_id": approval.reviewer_id,
        "decision": approval.decision, "reason_code": approval.reason_code,
        "created_at": _utc(approval.created_at, "created_at").isoformat(),
        "expires_at": _utc(approval.expires_at, "expires_at").isoformat(),
    }


def _valid_approval(approval: "HumanApproval") -> bool:
    try:
        _id(approval.approval_id, "approval_id")
        _id(approval.reviewer_id, "reviewer_id")
        if approval.decision not in _APPROVAL:
            return False
        if not isinstance(approval.reason_code, str) or not _ACTION.fullmatch(approval.reason_code):
            return False
        return hmac.compare_digest(
            approval.approval_hash, _canonical_hash(_approval_payload(approval))
        )
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class ExecutionPlan:
    plan_id: str
    policy_id: str
    request_id: str
    requester_id: str
    action: str
    parameters: Mapping[str, object]
    risk: str
    idempotency_key: str
    created_at: datetime
    plan_hash: str


def create_dry_run_plan(
    request: ActionRequest,
    policy: AutomationPolicy,
    *,
    now: datetime | None = None,
) -> ExecutionPlan:
    """Validate and fingerprint a plan without executing or scheduling it."""
    if not isinstance(request, ActionRequest) or not isinstance(policy, AutomationPolicy):
        raise TypeError("request y policy deben usar sus tipos de contrato.")
    if not policy.enabled:
        raise PermissionError("La política está deshabilitada.")
    if request.action not in policy.allowed_actions:
        raise PermissionError("La acción no está permitida por la política.")
    if _RISK_ORDER.index(request.risk) > _RISK_ORDER.index(policy.maximum_risk):
        raise PermissionError("El riesgo solicitado supera el máximo de la política.")
    created = _utc(now or datetime.now(timezone.utc), "now")
    payload = {
        "schema": "supervised_execution_plan_v1",
        "plan_id": str(uuid4()),
        "policy_id": policy.policy_id,
        "request_id": request.request_id,
        "requester_id": request.requester_id,
        "action": request.action,
        "parameters": dict(request.parameters),
        "risk": request.risk,
        "idempotency_key": request.idempotency_key,
        "created_at": created.isoformat(),
        "dry_run": True,
    }
    return ExecutionPlan(
        plan_id=payload["plan_id"], policy_id=policy.policy_id,
        request_id=request.request_id, requester_id=request.requester_id,
        action=request.action, parameters=dict(request.parameters),
        risk=request.risk, idempotency_key=request.idempotency_key,
        created_at=created, plan_hash=_canonical_hash(payload),
    )


@dataclass(frozen=True)
class HumanApproval:
    approval_id: str
    plan_id: str
    plan_hash: str
    reviewer_id: str
    decision: str
    reason_code: str
    created_at: datetime
    expires_at: datetime
    approval_hash: str


def record_human_approval(
    plan: ExecutionPlan,
    *,
    reviewer_id: str,
    decision: str,
    reason_code: str,
    expires_at: datetime,
    now: datetime | None = None,
) -> HumanApproval:
    """Record a reviewer decision; requester cannot approve their own plan."""
    if not isinstance(plan, ExecutionPlan):
        raise TypeError("plan debe ser ExecutionPlan.")
    if not _valid_plan(plan):
        raise ValueError("El plan no supera la verificación de integridad.")
    reviewer = _id(reviewer_id, "reviewer_id")
    if reviewer == plan.requester_id:
        raise PermissionError("El solicitante no puede aprobar su propia acción.")
    if decision not in _APPROVAL:
        raise ValueError("decision debe ser approved o rejected.")
    if not isinstance(reason_code, str) or not _ACTION.fullmatch(reason_code):
        raise ValueError("reason_code debe ser un código controlado.")
    created = _utc(now or datetime.now(timezone.utc), "now")
    expiry = _utc(expires_at, "expires_at")
    if expiry <= created or expiry - created > timedelta(days=7):
        raise ValueError("La aprobación debe vencer después de ahora y en un máximo de 7 días.")
    payload = {
        "schema": "supervised_human_approval_v1",
        "approval_id": str(uuid4()), "plan_id": plan.plan_id,
        "plan_hash": plan.plan_hash, "reviewer_id": reviewer,
        "decision": decision, "reason_code": reason_code,
        "created_at": created.isoformat(), "expires_at": expiry.isoformat(),
    }
    return HumanApproval(
        approval_id=payload["approval_id"], plan_id=plan.plan_id,
        plan_hash=plan.plan_hash, reviewer_id=reviewer,
        decision=decision, reason_code=reason_code, created_at=created,
        expires_at=expiry, approval_hash=_canonical_hash(payload),
    )


@dataclass(frozen=True)
class ActionResult:
    success: bool
    output_reference: str | None = None
    duration_seconds: float = 0.0
    reversible: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.success, bool) or not isinstance(self.reversible, bool):
            raise TypeError("success y reversible deben ser booleanos.")
        if self.output_reference is not None and (
            not isinstance(self.output_reference, str) or len(self.output_reference) > 256
        ):
            raise ValueError("output_reference debe ser texto de hasta 256 caracteres.")
        if isinstance(self.duration_seconds, bool) or not isinstance(self.duration_seconds, (int, float)):
            raise TypeError("duration_seconds debe ser numérico.")
        if not math.isfinite(self.duration_seconds) or self.duration_seconds < 0:
            raise ValueError("duration_seconds debe ser finito y no negativo.")


class ActionAdapter(Protocol):
    """Explicitly injected implementation; this package supplies no shell runner."""
    def execute(self, action: str, parameters: Mapping[str, object], *, idempotency_key: str) -> ActionResult:
        ...

    def rollback(self, action: str, parameters: Mapping[str, object], *, idempotency_key: str) -> bool:
        ...


@dataclass
class ExecutionLedger:
    """Process-local idempotency ledger. Durable deployments need transactional storage."""
    completed_keys: set[str] = field(default_factory=set)
    rollback_keys: set[str] = field(default_factory=set)
    execution_counts: dict[str, int] = field(default_factory=dict)
    records: list[dict[str, object]] = field(default_factory=list)


def execute_approved_plan(
    plan: ExecutionPlan,
    policy: AutomationPolicy,
    approval: HumanApproval | None,
    adapter: ActionAdapter,
    ledger: ExecutionLedger,
    *,
    now: datetime | None = None,
) -> dict[str, object]:
    """Execute one approved plan through the injected adapter and audit its outcome."""
    if not isinstance(plan, ExecutionPlan) or not isinstance(policy, AutomationPolicy):
        raise TypeError("plan y policy deben usar sus tipos de contrato.")
    if not isinstance(ledger, ExecutionLedger):
        raise TypeError("ledger debe ser ExecutionLedger.")
    if not _valid_plan(plan):
        raise PermissionError("El plan fue alterado o no supera la verificación de integridad.")
    if not policy.enabled or plan.policy_id != policy.policy_id:
        raise PermissionError("La política no está activa o no corresponde al plan.")
    if plan.action not in policy.allowed_actions or _RISK_ORDER.index(plan.risk) > _RISK_ORDER.index(policy.maximum_risk):
        raise PermissionError("El plan ya no cumple la política.")
    if policy.require_human_approval:
        if not isinstance(approval, HumanApproval):
            raise PermissionError("Se requiere aprobación humana explícita.")
        current = _utc(now or datetime.now(timezone.utc), "now")
        if not _valid_approval(approval):
            raise PermissionError("La aprobación no supera la verificación de integridad.")
        if approval.plan_id != plan.plan_id or not hmac.compare_digest(approval.plan_hash, plan.plan_hash):
            raise PermissionError("La aprobación no corresponde exactamente a este plan.")
        if approval.decision != "approved" or current >= approval.expires_at:
            raise PermissionError("La aprobación fue rechazada o expiró.")
        if approval.reviewer_id == plan.requester_id:
            raise PermissionError("El solicitante no puede aprobar su propia acción.")
    if plan.idempotency_key in ledger.completed_keys:
        raise ValueError("La clave de idempotencia ya fue ejecutada.")
    count = ledger.execution_counts.get(plan.plan_id, 0)
    if count >= policy.maximum_executions:
        raise PermissionError("El plan alcanzó su máximo de ejecuciones.")
    if not callable(getattr(adapter, "execute", None)):
        raise TypeError("adapter debe implementar execute.")
    result = adapter.execute(
        plan.action, dict(plan.parameters), idempotency_key=plan.idempotency_key
    )
    if not isinstance(result, ActionResult):
        raise TypeError("El adaptador debe devolver ActionResult.")
    if not math.isfinite(result.duration_seconds) or result.duration_seconds < 0:
        raise ValueError("duration_seconds debe ser finito y no negativo.")
    if result.duration_seconds > policy.maximum_runtime_seconds:
        raise TimeoutError("El adaptador informó una duración superior al límite de política.")
    if result.success:
        ledger.completed_keys.add(plan.idempotency_key)
    ledger.execution_counts[plan.plan_id] = count + 1
    record = {
        "schema": "supervised_execution_record_v1",
        "plan_id": plan.plan_id, "plan_hash": plan.plan_hash,
        "policy_id": policy.policy_id, "action": plan.action,
        "idempotency_key": plan.idempotency_key,
        "approval_id": approval.approval_id if approval else None,
        "success": result.success, "duration_seconds": result.duration_seconds,
        "output_reference": result.output_reference,
        "rollback_available": bool(policy.allow_rollback and result.reversible),
        "automated_policy_change": False,
    }
    ledger.records.append(record)
    return record


def rollback_execution(
    plan: ExecutionPlan,
    policy: AutomationPolicy,
    adapter: ActionAdapter,
    execution_record: Mapping[str, object],
    ledger: ExecutionLedger,
    *,
    idempotency_key: str,
) -> bool:
    """Request one rollback for a successful, explicitly reversible execution."""
    if not _valid_plan(plan):
        raise ValueError("El plan no supera la verificación de integridad.")
    if not policy.enabled or not policy.allow_rollback or plan.policy_id != policy.policy_id:
        raise PermissionError("La política no permite rollback o no corresponde al plan.")
    if not isinstance(execution_record, Mapping) or not isinstance(ledger, ExecutionLedger):
        raise TypeError("execution_record y ledger deben usar sus tipos de contrato.")
    if (
        execution_record.get("plan_id") != plan.plan_id
        or execution_record.get("plan_hash") != plan.plan_hash
        or execution_record.get("policy_id") != policy.policy_id
        or execution_record.get("action") != plan.action
        or execution_record.get("idempotency_key") != plan.idempotency_key
        or execution_record.get("success") is not True
        or execution_record.get("rollback_available") is not True
    ):
        raise PermissionError("El registro no acredita una ejecución reversible.")
    _id(idempotency_key, "idempotency_key")
    if idempotency_key == plan.idempotency_key or idempotency_key in ledger.rollback_keys:
        raise ValueError("La clave de rollback ya fue utilizada.")
    rollback = getattr(adapter, "rollback", None)
    if not callable(rollback):
        raise TypeError("adapter debe implementar rollback.")
    completed = bool(rollback(
        plan.action, dict(plan.parameters), idempotency_key=idempotency_key
    ))
    if completed:
        ledger.rollback_keys.add(idempotency_key)
    return completed
