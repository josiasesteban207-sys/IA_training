"""Append-only, hash-chained journal for supervised execution recovery.

The journal records intent before an external adapter is called and records its
outcome afterwards. A recovered "started" operation is marked indeterminate;
this module never retries external actions.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping


_SCHEMA = "ai_trainer_execution_event_v1"
_ZERO_HASH = "0" * 64
_EVENT_TYPES = {"started", "succeeded", "failed", "interrupted"}


class LedgerCorruptionError(ValueError):
    """Raised when the journal is malformed, truncated, or fails hash validation."""


@dataclass(frozen=True)
class LedgerEvent:
    sequence: int
    event_id: str
    event_type: str
    occurred_at: str
    payload: dict[str, object]
    previous_hash: str
    event_hash: str


@dataclass(frozen=True)
class RecoveryItem:
    idempotency_key: str
    plan_id: str
    status: str
    last_event_hash: str


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        dict(value), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ).encode("utf-8")


def _event_hash(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(body)).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DurableExecutionLedger:
    """Single-writer JSONL journal with integrity verification and safe replay.

    The file is append-only. Each line includes the previous event hash, making
    modification, reordering, and deletion of an interior event detectable during replay. A complete suffix deletion cannot be detected without an external checkpoint. This class
    serializes threads in one process and fsyncs each append. It does not claim
    cross-process writer coordination or protection against a malicious actor
    who can rewrite the entire file and recompute every hash.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self._lock = threading.RLock()
        self._events: list[LedgerEvent] = []
        self._operations: dict[str, dict[str, object]] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self._replay()

    @property
    def events(self) -> tuple[LedgerEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def _body(
        self, sequence: int, event_id: str, event_type: str,
        occurred_at: str, payload: dict[str, object], previous_hash: str,
    ) -> dict[str, Any]:
        return {
            "schema": _SCHEMA,
            "sequence": sequence,
            "event_id": event_id,
            "event_type": event_type,
            "occurred_at": occurred_at,
            "payload": payload,
            "previous_hash": previous_hash,
        }

    def _replay(self) -> None:
        self._events.clear()
        self._operations.clear()
        previous = _ZERO_HASH
        try:
            raw_lines = self.path.read_bytes().splitlines()
            for index, raw in enumerate(raw_lines, start=1):
                if not raw:
                    raise LedgerCorruptionError(f"Línea vacía en posición {index}.")
                try:
                    item = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise LedgerCorruptionError(f"Evento inválido en línea {index}.") from exc
                required = {
                    "schema", "sequence", "event_id", "event_type",
                    "occurred_at", "payload", "previous_hash", "event_hash",
                }
                if not isinstance(item, dict) or set(item) != required:
                    raise LedgerCorruptionError(f"Esquema inválido en línea {index}.")
                if item["schema"] != _SCHEMA or item["sequence"] != index:
                    raise LedgerCorruptionError(f"Secuencia o esquema inválido en línea {index}.")
                if item["event_type"] not in _EVENT_TYPES or not isinstance(item["payload"], dict):
                    raise LedgerCorruptionError(f"Tipo o payload inválido en línea {index}.")
                if item["previous_hash"] != previous:
                    raise LedgerCorruptionError(f"Cadena rota en línea {index}.")
                body = {key: item[key] for key in required if key != "event_hash"}
                expected = _event_hash(body)
                if not isinstance(item["event_hash"], str) or not hmac.compare_digest(
                    item["event_hash"], expected
                ):
                    raise LedgerCorruptionError(f"Hash inválido en línea {index}.")
                event = LedgerEvent(
                    sequence=index, event_id=item["event_id"],
                    event_type=item["event_type"], occurred_at=item["occurred_at"],
                    payload=item["payload"], previous_hash=previous,
                    event_hash=expected,
                )
                self._apply(event)
                self._events.append(event)
                previous = expected
        except OSError:
            raise

    def _apply(self, event: LedgerEvent) -> None:
        payload = event.payload
        key = payload.get("idempotency_key")
        plan_id = payload.get("plan_id")
        if not isinstance(key, str) or not key or not isinstance(plan_id, str) or not plan_id:
            raise LedgerCorruptionError("Evento sin plan_id o idempotency_key.")
        if event.event_type == "started":
            if key in self._operations:
                raise LedgerCorruptionError("Clave de idempotencia reutilizada en el journal.")
            self._operations[key] = {
                "plan_id": plan_id, "status": "started",
                "last_event_hash": event.event_hash,
            }
            return
        operation = self._operations.get(key)
        if operation is None or operation["plan_id"] != plan_id:
            raise LedgerCorruptionError("Evento final sin inicio correspondiente.")
        if operation["status"] != "started":
            raise LedgerCorruptionError("La operación ya tiene un estado terminal.")
        operation["status"] = {
            "succeeded": "succeeded",
            "failed": "failed",
            "interrupted": "unknown",
        }[event.event_type]
        operation["last_event_hash"] = event.event_hash

    def _append(self, event_type: str, payload: Mapping[str, object]) -> LedgerEvent:
        if event_type not in _EVENT_TYPES:
            raise ValueError("event_type no reconocido.")
        safe_payload = dict(payload)
        # Ensure payload is JSON-safe and deterministic before touching the file.
        _canonical(safe_payload)
        sequence = len(self._events) + 1
        previous = self._events[-1].event_hash if self._events else _ZERO_HASH
        event_id = hashlib.sha256(
            f"{sequence}:{_utc_now()}:{previous}".encode("utf-8")
        ).hexdigest()[:32]
        occurred_at = _utc_now()
        body = self._body(sequence, event_id, event_type, occurred_at, safe_payload, previous)
        digest = _event_hash(body)
        serialized = _canonical({**body, "event_hash": digest}) + b"\n"
        with self.path.open("ab") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        event = LedgerEvent(
            sequence, event_id, event_type, occurred_at, safe_payload, previous, digest
        )
        self._apply(event)
        self._events.append(event)
        return event

    def begin(self, *, plan_id: str, idempotency_key: str,
              approval_id: str | None = None) -> LedgerEvent:
        """Durably reserve an operation before invoking an external adapter."""
        if not isinstance(plan_id, str) or not plan_id:
            raise ValueError("plan_id es obligatorio.")
        if not isinstance(idempotency_key, str) or not idempotency_key:
            raise ValueError("idempotency_key es obligatorio.")
        if approval_id is not None and (not isinstance(approval_id, str) or not approval_id):
            raise ValueError("approval_id debe ser texto no vacío.")
        with self._lock:
            if idempotency_key in self._operations:
                raise ValueError("La clave ya existe en el ledger durable.")
            payload: dict[str, object] = {
                "plan_id": plan_id, "idempotency_key": idempotency_key,
            }
            if approval_id is not None:
                payload["approval_id"] = approval_id
            return self._append("started", payload)

    def finish(self, *, plan_id: str, idempotency_key: str,
               success: bool, result_reference: str | None = None) -> LedgerEvent:
        """Record an adapter outcome; callers must supply the observed result."""
        if not isinstance(success, bool):
            raise TypeError("success debe ser booleano.")
        if result_reference is not None and not isinstance(result_reference, str):
            raise TypeError("result_reference debe ser texto o None.")
        with self._lock:
            operation = self._operations.get(idempotency_key)
            if operation is None or operation["plan_id"] != plan_id:
                raise ValueError("No existe una reserva coincidente.")
            if operation["status"] != "started":
                raise ValueError("La operación ya no está pendiente.")
            payload: dict[str, object] = {
                "plan_id": plan_id, "idempotency_key": idempotency_key,
                "success": success,
            }
            if result_reference is not None:
                payload["result_reference"] = result_reference[:256]
            return self._append("succeeded" if success else "failed", payload)

    def recover(self) -> tuple[RecoveryItem, ...]:
        """Mark interrupted starts as unknown; never re-execute them."""
        with self._lock:
            pending = [
                (key, str(value["plan_id"]))
                for key, value in self._operations.items()
                if value["status"] == "started"
            ]
            for key, plan_id in pending:
                self._append("interrupted", {
                    "plan_id": plan_id, "idempotency_key": key,
                    "reason": "process_interruption_or_outcome_unknown",
                })
            return tuple(
                RecoveryItem(
                    idempotency_key=key,
                    plan_id=str(value["plan_id"]),
                    status=str(value["status"]),
                    last_event_hash=str(value["last_event_hash"]),
                )
                for key, value in sorted(self._operations.items())
            )

    def verify(self) -> bool:
        """Re-read the journal and verify the complete hash chain and state transitions."""
        with self._lock:
            original = self._events[:]
            original_operations = {key: dict(value) for key, value in self._operations.items()}
            self._replay()
            valid = len(self._events) == len(original)
            if valid:
                valid = all(a.event_hash == b.event_hash for a, b in zip(self._events, original))
            if not valid:
                raise LedgerCorruptionError("La verificación no coincide con el estado cargado.")
            self._operations = original_operations
            return True
