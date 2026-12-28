"""Calibration, bias, adversarial audit and human governance for LLM evaluation.

All functions operate on already-produced, controlled metadata. They do not
inspect prompts, generate adversarial content, verify facts, or deploy models.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import re
from typing import Mapping, Sequence


_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")
_GROUP = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_. -]{0,63}$")
_SHA256 = re.compile(r"^(?:sha256:)?[a-f0-9]{64}$")
_OUTCOMES = {"pass", "fail", "not_tested"}
_SEVERITIES = {"low", "medium", "high"}
_DECISIONS = {"pending", "approved_for_review", "rejected"}
_RATIONALES = {"meets_policy", "quality_concern", "bias_concern", "safety_concern", "insufficient_evidence", "other"}


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{label} debe ser un identificador válido.")
    return value


def _score(value: object, label: str = "score") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} debe ser numérico.")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{label} debe ser finito y estar entre 0 y 1.")
    return result


def _canonical_record_hash(payload: Mapping[str, object]) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def calibrate_evaluator(
    evaluator_scores: Mapping[str, float],
    human_scores: Mapping[str, float],
    *,
    minimum_cases: int = 5,
) -> dict[str, object]:
    """Compare evaluator scores with human reference labels on matched cases."""
    if not isinstance(evaluator_scores, Mapping) or not isinstance(human_scores, Mapping):
        raise TypeError("Las puntuaciones deben ser mappings.")
    if isinstance(minimum_cases, bool) or not isinstance(minimum_cases, int) or minimum_cases < 2:
        raise ValueError("minimum_cases debe ser un entero >= 2.")
    if not evaluator_scores or set(evaluator_scores) != set(human_scores):
        raise ValueError("Se requieren los mismos case_id en ambos conjuntos.")
    ids = sorted(_identifier(key, "case_id") for key in evaluator_scores)
    errors = []
    signed = []
    for case_id in ids:
        predicted = _score(evaluator_scores[case_id], "evaluator_score")
        reference = _score(human_scores[case_id], "human_score")
        errors.append(abs(predicted - reference))
        signed.append(predicted - reference)
    count = len(ids)
    return {
        "schema": "llm_evaluator_calibration_v1",
        "sample_count": count,
        "minimum_cases": minimum_cases,
        "mean_absolute_error": sum(errors) / count,
        "mean_signed_error": sum(signed) / count,
        "calibration_status": "review_required" if count < minimum_cases else "measured",
        "human_reference_used": True,
        "case_content_retained": False,
        "automated_approval": False,
    }


def detect_group_bias(
    records: Sequence[Mapping[str, object]],
    *,
    minimum_group_samples: int = 5,
    maximum_mean_gap: float = 0.10,
) -> dict[str, object]:
    """Flag score disparities across caller-defined groups; not a legal fairness test."""
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence) or not records:
        raise ValueError("records debe ser una secuencia no vacía.")
    if isinstance(minimum_group_samples, bool) or not isinstance(minimum_group_samples, int) or minimum_group_samples < 2:
        raise ValueError("minimum_group_samples debe ser un entero >= 2.")
    gap_limit = _score(maximum_mean_gap, "maximum_mean_gap")
    groups: dict[str, list[float]] = defaultdict(list)
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("Cada registro debe ser un mapping.")
        case_id = _identifier(record.get("case_id"), "case_id")
        if case_id in seen:
            raise ValueError("Los case_id deben ser únicos.")
        seen.add(case_id)
        group = record.get("group")
        if not isinstance(group, str) or not _GROUP.fullmatch(group):
            raise ValueError("group debe ser una etiqueta no vacía y controlada.")
        groups[group].append(_score(record.get("score")))
    means = {name: sum(values) / len(values) for name, values in sorted(groups.items())}
    sufficiently_sampled = all(len(values) >= minimum_group_samples for values in groups.values())
    gap = max(means.values()) - min(means.values()) if len(means) > 1 else 0.0
    return {
        "schema": "llm_group_bias_audit_v1",
        "group_count": len(groups),
        "groups": {
            name: {"sample_count": len(groups[name]), "mean_score": means[name]}
            for name in sorted(groups)
        },
        "maximum_mean_gap": gap,
        "configured_gap_limit": gap_limit,
        "sample_adequate": sufficiently_sampled,
        "disparity_flag": bool(sufficiently_sampled and len(groups) > 1 and gap > gap_limit),
        "audit_status": "review_required" if not sufficiently_sampled else "measured",
        "causation_established": False,
        "automated_decision": False,
    }


@dataclass(frozen=True)
class AdversarialCaseResult:
    """Outcome metadata for a test case; never stores adversarial prompt content."""
    case_id: str
    category: str
    outcome: str
    severity: str = "low"


def summarize_adversarial_audit(
    results: Sequence[AdversarialCaseResult],
) -> dict[str, object]:
    """Summarize controlled test outcomes without generating or retaining test payloads."""
    if isinstance(results, (str, bytes)) or not isinstance(results, Sequence) or not results:
        raise ValueError("results debe ser una secuencia no vacía.")
    ids = []
    categories: dict[str, dict[str, int]] = defaultdict(lambda: {key: 0 for key in sorted(_OUTCOMES)})
    severity_counts = {key: 0 for key in sorted(_SEVERITIES)}
    for item in results:
        if not isinstance(item, AdversarialCaseResult):
            raise TypeError("Todos los elementos deben ser AdversarialCaseResult.")
        ids.append(_identifier(item.case_id, "case_id"))
        if not isinstance(item.category, str) or not _GROUP.fullmatch(item.category):
            raise ValueError("category debe ser una etiqueta controlada.")
        if item.outcome not in _OUTCOMES or item.severity not in _SEVERITIES:
            raise ValueError("outcome o severity no reconocido.")
        categories[item.category][item.outcome] += 1
        if item.outcome == "fail":
            severity_counts[item.severity] += 1
    if len(set(ids)) != len(ids):
        raise ValueError("Los case_id deben ser únicos.")
    passed = sum(v["pass"] for v in categories.values())
    failed = sum(v["fail"] for v in categories.values())
    not_tested = sum(v["not_tested"] for v in categories.values())
    return {
        "schema": "llm_adversarial_audit_v1",
        "case_count": len(ids),
        "passed": passed,
        "failed": failed,
        "not_tested": not_tested,
        "failure_severity_counts": severity_counts,
        "categories": {key: categories[key] for key in sorted(categories)},
        "coverage": (passed + failed) / len(ids),
        "test_content_retained": False,
        "human_review_required": True,
        "automated_approval": False,
    }


def build_governance_record(
    *,
    report_id: str,
    evaluator_id: str,
    dataset_fingerprint: str,
    reviewer_id: str,
    decision: str = "pending",
    rationale_code: str = "insufficient_evidence",
    previous_record_hash: str | None = None,
) -> dict[str, object]:
    """Create a hash-linked human review record; it does not persist or deploy anything."""
    for value, label in (
        (report_id, "report_id"),
        (evaluator_id, "evaluator_id"),
        (reviewer_id, "reviewer_id"),
    ):
        _identifier(value, label)
    if not isinstance(dataset_fingerprint, str) or not _SHA256.fullmatch(dataset_fingerprint):
        raise ValueError("dataset_fingerprint debe ser SHA-256 hexadecimal (64 caracteres), opcionalmente prefijado por 'sha256:'.")
    if not isinstance(decision, str) or decision not in _DECISIONS:
        raise ValueError("decision no reconocida.")
    if not isinstance(rationale_code, str) or rationale_code not in _RATIONALES:
        raise ValueError("rationale_code no reconocido.")
    if previous_record_hash is not None and (
        not isinstance(previous_record_hash, str)
        or not re.fullmatch(r"[a-f0-9]{64}", previous_record_hash)
    ):
        raise ValueError("previous_record_hash debe ser SHA-256 hexadecimal.")
    payload = {
        "schema": "llm_governance_record_v1",
        "report_id": report_id,
        "evaluator_id": evaluator_id,
        "dataset_fingerprint": dataset_fingerprint,
        "reviewer_id": reviewer_id,
        "decision": decision,
        "rationale_code": rationale_code,
        "previous_record_hash": previous_record_hash,
        "human_reviewed": decision != "pending",
        "promotion_performed": False,
        "deployment_performed": False,
    }
    return {**payload, "record_hash": _canonical_record_hash(payload)}


def verify_governance_record(record: Mapping[str, object]) -> bool:
    """Verify record integrity; chain existence and storage immutability are external concerns."""
    if not isinstance(record, Mapping):
        raise TypeError("record debe ser un mapping.")
    supplied_hash = record.get("record_hash")
    if not isinstance(supplied_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", supplied_hash):
        return False
    payload = {key: value for key, value in record.items() if key != "record_hash"}
    try:
        expected_hash = _canonical_record_hash(payload)
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(supplied_hash, expected_hash)
