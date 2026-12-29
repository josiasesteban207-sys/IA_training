"""Read-only platform readiness aggregation for AI_TRAINER.

This module summarizes caller-supplied subsystem checks. It does not probe,
import, train, deploy, schedule, or execute any subsystem.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from typing import Iterable


_COMPONENT_STATUSES = {"ready", "degraded", "unavailable"}
_REPORT_STATUSES = {"ready", "degraded", "blocked"}


@dataclass(frozen=True)
class ComponentCheck:
    """A sanitized, caller-supplied observation about one platform component."""

    component: str
    status: str
    required: bool = True
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.component, str) or not self.component.strip():
            raise ValueError("component debe ser texto no vacío.")
        if len(self.component) > 100:
            raise ValueError("component supera 100 caracteres.")
        if self.status not in _COMPONENT_STATUSES:
            raise ValueError("status debe ser ready, degraded o unavailable.")
        if not isinstance(self.required, bool):
            raise TypeError("required debe ser booleano.")
        if not isinstance(self.detail, str) or len(self.detail) > 500:
            raise ValueError("detail debe ser texto de hasta 500 caracteres.")


@dataclass(frozen=True)
class PlatformReadinessReport:
    status: str
    checked_at: str
    total_components: int
    ready_components: int
    degraded_components: int
    unavailable_components: int
    required_blockers: tuple[str, ...]
    warnings: tuple[str, ...]
    components: tuple[ComponentCheck, ...]
    report_hash: str


def _timestamp(value: datetime | None) -> str:
    current = value or datetime.now(timezone.utc)
    if not isinstance(current, datetime) or current.tzinfo is None:
        raise ValueError("checked_at debe ser datetime con zona horaria.")
    return current.astimezone(timezone.utc).isoformat()


def _payload(
    checked_at: str, components: tuple[ComponentCheck, ...],
) -> dict[str, object]:
    return {
        "schema": "ai_trainer_platform_readiness_v1",
        "checked_at": checked_at,
        "components": [
            {
                "component": item.component,
                "status": item.status,
                "required": item.required,
                "detail": item.detail,
            }
            for item in components
        ],
    }


def evaluate_platform_readiness(
    checks: Iterable[ComponentCheck],
    *,
    checked_at: datetime | None = None,
) -> PlatformReadinessReport:
    """Aggregate explicit observations into a deterministic readiness report.

    A required unavailable component blocks readiness. Degraded components
    produce a degraded report. Optional unavailable components are warnings.
    Empty input is blocked because no platform capability was verified.
    """
    if isinstance(checks, (str, bytes)):
        raise TypeError("checks debe ser un iterable de ComponentCheck.")
    items = tuple(checks)
    if any(not isinstance(item, ComponentCheck) for item in items):
        raise TypeError("Todos los elementos deben ser ComponentCheck.")
    names = [item.component for item in items]
    if len(names) != len(set(names)):
        raise ValueError("component duplicado en el informe.")

    items = tuple(sorted(items, key=lambda item: item.component))
    stamp = _timestamp(checked_at)
    blockers = tuple(
        item.component for item in items
        if item.required and item.status == "unavailable"
    )
    warnings = tuple(
        item.component for item in items
        if item.status == "degraded" or (
            not item.required and item.status == "unavailable"
        )
    )

    if not items or blockers:
        status = "blocked"
    elif warnings:
        status = "degraded"
    else:
        status = "ready"

    counts = {
        state: sum(item.status == state for item in items)
        for state in _COMPONENT_STATUSES
    }
    canonical = json.dumps(
        _payload(stamp, items),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()

    return PlatformReadinessReport(
        status=status,
        checked_at=stamp,
        total_components=len(items),
        ready_components=counts["ready"],
        degraded_components=counts["degraded"],
        unavailable_components=counts["unavailable"],
        required_blockers=blockers,
        warnings=warnings,
        components=items,
        report_hash=digest,
    )
