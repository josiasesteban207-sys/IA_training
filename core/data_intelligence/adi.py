"""Autonomous Data Intelligence governance core (Level 2 first, Level 3 gated)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any

from core.datasets.intake import DataIntakeReport, DataIntakeService


class AutonomyLevel(str, Enum):
    SUPERVISED = "level_2_supervised"
    CONTROLLED = "level_3_controlled"


class CandidateState(str, Enum):
    ACCEPTED_FOR_REVIEW = "accepted_for_review"
    ADMITTED = "admitted"
    REJECTED = "rejected"
    NEEDS_REVIEW = "needs_review"


@dataclass(frozen=True)
class ADIPolicy:
    """Versioned admission policy. Defaults are deliberately Level 2 and fail-closed."""
    version: str = "1.0"
    autonomy_level: AutonomyLevel = AutonomyLevel.SUPERVISED
    allowed_sources: tuple[str, ...] = ("local",)
    allowed_licenses: tuple[str, ...] = ()
    allowed_formats: tuple[str, ...] = ("tabular_csv", "chat_jsonl", "image_folder", "text_corpus")
    minimum_quality: float = 0.80
    minimum_relevance: float = 0.70
    maximum_files: int = 100_000
    maximum_bytes: int = 8 * 1024 * 1024 * 1024
    require_verified_provenance: bool = True
    require_verified_license: bool = True
    level_3_activation_approved: bool = False

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("La versión de política no puede estar vacía.")
        for name, value in (("minimum_quality", self.minimum_quality), ("minimum_relevance", self.minimum_relevance)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{name} debe estar entre 0 y 1.")
        for name, value in (("maximum_files", self.maximum_files), ("maximum_bytes", self.maximum_bytes)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} debe ser un entero positivo.")
        if not isinstance(self.autonomy_level, AutonomyLevel):
            raise ValueError("autonomy_level debe ser AutonomyLevel.")
        if not isinstance(self.level_3_activation_approved, bool):
            raise ValueError("level_3_activation_approved debe ser booleano.")
        if self.autonomy_level is AutonomyLevel.CONTROLLED and not self.level_3_activation_approved:
            raise ValueError("Nivel 3 requiere aprobación explícita de activación tras revisar la preparación.")


@dataclass(frozen=True)
class ADICandidate:
    candidate_id: str
    source_kind: str
    source_reference: str
    detected_format: str
    dataset_sha256: str
    file_count: int
    total_bytes: int
    license_id: str | None
    license_verified: bool
    provenance_verified: bool
    quality_score: float
    relevance_score: float
    quality_verified: bool
    duplicate: bool = False

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.source_kind or not self.source_reference:
            raise ValueError("Identidad y referencia del candidato son obligatorias.")
        if len(self.dataset_sha256) != 64 or any(char not in "0123456789abcdef" for char in self.dataset_sha256):
            raise ValueError("dataset_sha256 debe ser un SHA-256 hexadecimal.")
        for name, value in (("file_count", self.file_count), ("total_bytes", self.total_bytes)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} debe ser un entero no negativo.")
        for name, value in (("quality_score", self.quality_score), ("relevance_score", self.relevance_score)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{name} debe estar entre 0 y 1.")
        for name, value in (("license_verified", self.license_verified), ("provenance_verified", self.provenance_verified), ("quality_verified", self.quality_verified), ("duplicate", self.duplicate)):
            if not isinstance(value, bool):
                raise ValueError(f"{name} debe ser booleano.")


@dataclass(frozen=True)
class AdmissionDecision:
    candidate_id: str
    state: CandidateState
    reasons: tuple[str, ...]
    policy_version: str
    autonomy_level: AutonomyLevel
    decided_at: str
    approval_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["state"] = self.state.value
        value["autonomy_level"] = self.autonomy_level.value
        return value


class ADIAuditLog:
    """Append-only hash-chained JSONL audit log."""
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def append(self, event: dict[str, Any]) -> str:
        with self._lock:
            if not self.verify():
                raise ValueError("El registro de auditoría ADI no supera la verificación de integridad.")
            previous = "0" * 64
            if self.path.exists():
                with self.path.open("r", encoding="utf-8") as stream:
                    for line in stream:
                        if line.strip():
                            previous = json.loads(line)["record_hash"]
            record = {"previous_hash": previous, "event": event}
            canonical = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            digest = sha256(canonical.encode("utf-8")).hexdigest()
            record["record_hash"] = digest
            encoded = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(encoded + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            return digest

    def verify(self) -> bool:
        previous = "0" * 64
        if not self.path.exists():
            return True
        with self.path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                digest = record.pop("record_hash")
                if record.get("previous_hash") != previous:
                    return False
                canonical = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                expected = sha256(canonical.encode("utf-8")).hexdigest()
                if digest != expected:
                    return False
                previous = digest
        return True


class AutonomousDataIntelligence:
    """Prepares candidates and governs admission; never launches model training."""
    def __init__(
        self,
        policy: ADIPolicy | None = None,
        *,
        intake: DataIntakeService | None = None,
        audit_path: str | Path = "data/adi/audit.jsonl",
        state_path: str | Path | None = None,
    ) -> None:
        self.policy = policy or ADIPolicy()
        self.intake = intake or DataIntakeService()
        self.audit = ADIAuditLog(audit_path)
        self.state_path = Path(state_path) if state_path is not None else self.audit.path.with_name("state.json")
        self._decisions: dict[str, AdmissionDecision] = {}
        self._candidates: dict[str, ADICandidate] = {}
        self._lock = threading.RLock()
        self._load_state()


    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != 1 or set(payload) != {"schema_version", "records"}:
                raise ValueError("Versión o estructura de estado ADI no compatible.")
            candidates: dict[str, ADICandidate] = {}
            decisions: dict[str, AdmissionDecision] = {}
            for item in payload["records"]:
                raw_candidate = item["candidate"]
                raw_decision = item["decision"]
                candidate = ADICandidate(**raw_candidate)
                decision = AdmissionDecision(
                    candidate_id=raw_decision["candidate_id"],
                    state=CandidateState(raw_decision["state"]),
                    reasons=tuple(raw_decision["reasons"]),
                    policy_version=raw_decision["policy_version"],
                    autonomy_level=AutonomyLevel(raw_decision["autonomy_level"]),
                    decided_at=raw_decision["decided_at"],
                    approval_id=raw_decision.get("approval_id"),
                )
                if candidate.candidate_id != decision.candidate_id:
                    raise ValueError("Identificadores de candidato y decisión no coinciden.")
                candidates[candidate.candidate_id] = candidate
                decisions[candidate.candidate_id] = decision
            self._candidates = candidates
            self._decisions = decisions
        except (OSError, UnicodeError, TypeError, KeyError, ValueError) as error:
            raise ValueError(f"No se pudo cargar el estado ADI: {error}") from error

    def _persist_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        records = []
        for candidate_id in sorted(self._candidates):
            decision = self._decisions[candidate_id]
            records.append({
                "candidate": asdict(self._candidates[candidate_id]),
                "decision": decision.to_dict(),
            })
        payload = {"schema_version": 1, "records": records}
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        fd, temporary_name = tempfile.mkstemp(prefix=self.state_path.name + ".", suffix=".tmp", dir=self.state_path.parent)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(encoded + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.state_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _score(name: str, value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"{name} debe estar entre 0 y 1.")
        return float(value)

    def inspect_local(
        self,
        source: str | Path,
        *,
        license_id: str | None,
        license_verified: bool,
        provenance_verified: bool = False,
        quality_score: float | None = None,
        relevance_score: float = 0.0,
        quality_verified: bool | None = None,
    ) -> tuple[ADICandidate, DataIntakeReport, AdmissionDecision]:
        for name, value in (("license_verified", license_verified), ("provenance_verified", provenance_verified), ("quality_verified", quality_verified)):
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} debe ser booleano.")
        report = self.intake.inspect(source)
        structural_score = (report.valid_files / report.total_files) if report.total_files else 0.0
        structural_verified = report.total_files > 0 and report.rejected_files == 0 and bool(report.candidate_families)
        candidate = ADICandidate(
            candidate_id=sha256(f"{report.dataset_sha256}|local|{str(source)}".encode("utf-8")).hexdigest(),
            source_kind="local",
            source_reference=str(Path(source).expanduser().resolve()),
            detected_format=report.detected_format,
            dataset_sha256=report.dataset_sha256,
            file_count=report.total_files,
            total_bytes=report.total_bytes,
            license_id=license_id,
            license_verified=bool(license_verified),
            provenance_verified=bool(provenance_verified),
            quality_score=self._score("quality_score", structural_score if quality_score is None else quality_score),
            relevance_score=self._score("relevance_score", relevance_score),
            quality_verified=structural_verified if quality_verified is None else bool(quality_verified),
        )
        decision = self.evaluate(candidate)
        return candidate, report, decision

    def evaluate(self, candidate: ADICandidate) -> AdmissionDecision:
        policy = self.policy
        with self._lock:
            duplicate_exists = any(
                item.dataset_sha256 == candidate.dataset_sha256
                and item.candidate_id != candidate.candidate_id
                for item in self._candidates.values()
            )
        if duplicate_exists and not candidate.duplicate:
            candidate = replace(candidate, duplicate=True)
        reasons: list[str] = []
        hard_failures: list[str] = []
        review_required: list[str] = []
        if candidate.source_kind not in policy.allowed_sources:
            hard_failures.append("source_not_allowlisted")
        if candidate.detected_format not in policy.allowed_formats:
            hard_failures.append("format_not_allowlisted_or_not_trainable")
        if candidate.file_count <= 0 or candidate.file_count > policy.maximum_files:
            hard_failures.append("file_count_out_of_policy")
        if candidate.total_bytes <= 0 or candidate.total_bytes > policy.maximum_bytes:
            hard_failures.append("dataset_size_out_of_policy")
        if candidate.duplicate:
            hard_failures.append("duplicate_dataset")
        if policy.require_verified_provenance and not candidate.provenance_verified:
            review_required.append("provenance_not_verified")
        if policy.require_verified_license and not candidate.license_verified:
            review_required.append("license_not_verified")
        if candidate.license_id is None or candidate.license_id not in policy.allowed_licenses:
            review_required.append("license_not_allowlisted")
        if not candidate.quality_verified:
            review_required.append("quality_not_verified")
        if candidate.quality_score < policy.minimum_quality:
            review_required.append("quality_below_threshold")
        if candidate.relevance_score < policy.minimum_relevance:
            review_required.append("relevance_below_threshold")
        if hard_failures:
            state = CandidateState.REJECTED
            reasons.extend(hard_failures)
        elif review_required:
            state = CandidateState.NEEDS_REVIEW
            reasons.extend(review_required)
        elif policy.autonomy_level is AutonomyLevel.SUPERVISED:
            state = CandidateState.ACCEPTED_FOR_REVIEW
            reasons.append("level_2_requires_explicit_human_approval")
        else:
            state = CandidateState.ADMITTED
            reasons.append("all_level_3_policy_gates_passed")
        decision = AdmissionDecision(
            candidate.candidate_id, state, tuple(reasons), policy.version, policy.autonomy_level,
            datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._candidates[candidate.candidate_id] = candidate
            self._decisions[candidate.candidate_id] = decision
            self.audit.append({"action": "evaluate", "candidate": asdict(candidate), "decision": decision.to_dict()})
            self._persist_state()
        return decision

    def approve(self, candidate_id: str, *, reviewer: str, expected_dataset_sha256: str) -> AdmissionDecision:
        if not reviewer.strip():
            raise ValueError("Se requiere un identificador de revisor.")
        if len(expected_dataset_sha256) != 64 or any(char not in "0123456789abcdef" for char in expected_dataset_sha256):
            raise ValueError("expected_dataset_sha256 debe ser un SHA-256 hexadecimal.")
        with self._lock:
            current = self._decisions.get(candidate_id)
            if current is None:
                raise KeyError("Candidato no evaluado.")
            if current.state is not CandidateState.ACCEPTED_FOR_REVIEW:
                raise ValueError("Solo se pueden aprobar candidatos aceptados para revisión en Nivel 2.")
            candidate = self._candidates[candidate_id]
            if expected_dataset_sha256 != candidate.dataset_sha256:
                raise ValueError("El hash del dataset cambió; vuelve a inspeccionar el candidato.")
            event = {
                "action": "human_approval", "candidate_id": candidate_id,
                "expected_dataset_sha256": expected_dataset_sha256, "reviewer": reviewer.strip(),
                "policy_version": self.policy.version,
            }
            approval_id = self.audit.append(event)
            decision = replace(
                current, state=CandidateState.ADMITTED,
                reasons=("explicit_human_approval_recorded",), approval_id=approval_id,
                decided_at=datetime.now(timezone.utc).isoformat(),
            )
            self._decisions[candidate_id] = decision
            self.audit.append({"action": "admitted", "decision": decision.to_dict()})
            self._persist_state()
            return decision

    def quarantine(self, candidate_id: str, *, reviewer: str, reason: str) -> AdmissionDecision:
        if not reviewer.strip() or not reason.strip():
            raise ValueError("Se requieren revisor y motivo de cuarentena.")
        with self._lock:
            current = self._decisions.get(candidate_id)
            if current is None:
                raise KeyError("Candidato no evaluado.")
            event_hash = self.audit.append({
                "action": "quarantine", "candidate_id": candidate_id,
                "reviewer": reviewer.strip(), "reason": reason.strip(),
                "dataset_sha256": self._candidates[candidate_id].dataset_sha256,
            })
            decision = replace(
                current, state=CandidateState.REJECTED,
                reasons=("quarantined", reason.strip()), approval_id=event_hash,
                decided_at=datetime.now(timezone.utc).isoformat(),
            )
            self._decisions[candidate_id] = decision
            self._persist_state()
            return decision

    def get_decision(self, candidate_id: str) -> AdmissionDecision | None:
        with self._lock:
            return self._decisions.get(candidate_id)

    def transition_readiness(self, reviewed_samples: int, *, false_accept_rate: float | None, false_reject_rate: float | None, dry_run_passed: bool, rollback_tests_passed: bool, audit_verified: bool | None = None, maximum_false_accept_rate: float = 0.01, maximum_false_reject_rate: float = 0.10) -> dict[str, Any]:
        if isinstance(reviewed_samples, bool) or not isinstance(reviewed_samples, int) or reviewed_samples < 0:
            raise ValueError("reviewed_samples debe ser un entero no negativo.")
        for name, value in (("maximum_false_accept_rate", maximum_false_accept_rate), ("maximum_false_reject_rate", maximum_false_reject_rate)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{name} debe estar entre 0 y 1.")
        metrics_ok = (
            false_accept_rate is not None and not isinstance(false_accept_rate, bool)
            and isinstance(false_accept_rate, (int, float)) and 0 <= false_accept_rate <= maximum_false_accept_rate
            and false_reject_rate is not None and not isinstance(false_reject_rate, bool)
            and isinstance(false_reject_rate, (int, float)) and 0 <= false_reject_rate <= maximum_false_reject_rate
        )
        audit_ok = self.audit.verify() if audit_verified is None else bool(audit_verified) and self.audit.verify()
        ready = reviewed_samples >= 100 and metrics_ok and dry_run_passed and rollback_tests_passed and audit_ok
        return {
            "ready": ready, "reviewed_samples": reviewed_samples,
            "minimum_reviewed_samples": 100, "false_accept_rate": false_accept_rate,
            "false_reject_rate": false_reject_rate, "maximum_false_accept_rate": maximum_false_accept_rate,
            "maximum_false_reject_rate": maximum_false_reject_rate, "dry_run_passed": bool(dry_run_passed),
            "rollback_tests_passed": bool(rollback_tests_passed), "audit_verified": audit_ok,
            "policy_version": self.policy.version,
            "note": "Readiness is advisory; Level 3 still requires explicit policy configuration and deployment approval.",
        }


__all__ = [
    "ADIAuditLog", "ADICandidate", "ADIPolicy", "AdmissionDecision",
    "AutonomyLevel", "AutonomousDataIntelligence", "CandidateState",
]