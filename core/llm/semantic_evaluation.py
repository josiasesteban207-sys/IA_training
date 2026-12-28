"""Pluggable evaluation contracts and auditable LLM comparison utilities.

This module orchestrates evaluators supplied by callers. It does not implement
an LLM judge, claim factual verification, or make promotion/deployment decisions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import statistics
from typing import Mapping, Protocol, Sequence


_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")
_SUPPORT_STATES = {"supported", "unsupported", "unverified"}
_CONTRADICTION_STATES = {"none", "present", "unreviewed"}


@dataclass(frozen=True)
class EvaluationCase:
    """One in-memory evaluation case; text is never copied into reports."""

    case_id: str
    prompt: str
    candidate: str
    reference: str | None = None
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not self.case_id.strip() or len(self.case_id) > 128:
            raise ValueError("case_id debe ser texto no vacío de hasta 128 caracteres.")
        for name, value in (("prompt", self.prompt), ("candidate", self.candidate)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} debe ser texto no vacío.")
        if self.reference is not None and not isinstance(self.reference, str):
            raise TypeError("reference debe ser texto o None.")
        if isinstance(self.evidence, (str, bytes)) or not isinstance(self.evidence, tuple):
            raise TypeError("evidence debe ser una tupla de textos.")
        if any(not isinstance(item, str) or not item.strip() for item in self.evidence):
            raise ValueError("Cada evidencia debe ser texto no vacío.")


@dataclass(frozen=True)
class EvaluationResult:
    """Numeric dimensions and controlled finding codes, never free-form notes."""

    case_id: str
    scores: Mapping[str, float]
    finding_codes: tuple[str, ...] = field(default_factory=tuple)


class Evaluator(Protocol):
    """Contract implemented by a local, remote, deterministic, or human evaluator."""

    evaluator_id: str

    def evaluate(self, case: EvaluationCase) -> EvaluationResult:
        """Evaluate one case and return normalized scores."""


def _validate_name(value: str, label: str) -> None:
    if not isinstance(value, str) or not _NAME_PATTERN.fullmatch(value):
        raise ValueError(f"{label} debe ser un identificador corto en formato slug.")


def _validate_report(report: Mapping[str, object]) -> tuple[str, dict[str, dict[str, float]]]:
    if not isinstance(report, Mapping):
        raise TypeError("Cada informe debe ser un mapping.")
    evaluator_id = report.get("evaluator_id")
    _validate_name(evaluator_id, "evaluator_id")
    raw_results = report.get("results")
    if not isinstance(raw_results, list) or not raw_results:
        raise ValueError("El informe debe contener resultados no vacíos.")
    normalized: dict[str, dict[str, float]] = {}
    for item in raw_results:
        if not isinstance(item, Mapping):
            raise ValueError("Cada resultado debe ser un mapping.")
        case_id, scores = item.get("case_id"), item.get("scores")
        if not isinstance(case_id, str) or not case_id or case_id in normalized:
            raise ValueError("Los case_id deben ser únicos y no vacíos.")
        if not isinstance(scores, Mapping) or not scores:
            raise ValueError("Cada resultado debe incluir dimensiones.")
        normalized_scores: dict[str, float] = {}
        for dimension, score in scores.items():
            _validate_name(dimension, "dimension")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError("Las puntuaciones deben ser numéricas.")
            value = float(score)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("Las puntuaciones deben ser finitas y estar entre 0 y 1.")
            normalized_scores[dimension] = value
        normalized[case_id] = normalized_scores
    dimension_sets = {tuple(sorted(scores)) for scores in normalized.values()}
    if len(dimension_sets) != 1:
        raise ValueError("Todos los casos deben usar las mismas dimensiones.")
    return evaluator_id, normalized


def run_evaluation(
    cases: Sequence[EvaluationCase], evaluator: Evaluator
) -> dict[str, object]:
    """Run an injected evaluator and retain only IDs, numeric scores and finding codes."""
    if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence) or not cases:
        raise ValueError("cases debe ser una secuencia no vacía.")
    if len(cases) > 10_000:
        raise ValueError("El lote supera el límite de 10000 casos.")
    if any(not isinstance(case, EvaluationCase) for case in cases):
        raise TypeError("Todos los casos deben ser EvaluationCase.")
    case_ids = [case.case_id for case in cases]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Los case_id deben ser únicos.")
    evaluator_id = getattr(evaluator, "evaluator_id", None)
    _validate_name(evaluator_id, "evaluator_id")
    evaluate = getattr(evaluator, "evaluate", None)
    if not callable(evaluate):
        raise TypeError("El evaluador debe implementar evaluate(case).")

    results: list[dict[str, object]] = []
    dimensions: dict[str, list[float]] = {}
    for case in cases:
        result = evaluate(case)
        if not isinstance(result, EvaluationResult):
            raise TypeError("El evaluador debe devolver EvaluationResult.")
        if result.case_id != case.case_id:
            raise ValueError("El evaluador devolvió un case_id distinto al solicitado.")
        if not isinstance(result.scores, Mapping) or not result.scores:
            raise ValueError("Cada resultado debe incluir al menos una dimensión.")
        clean_scores: dict[str, float] = {}
        for dimension, score in result.scores.items():
            _validate_name(dimension, "dimension")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError("Las puntuaciones deben ser numéricas.")
            value = float(score)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("Las puntuaciones deben ser finitas y estar entre 0 y 1.")
            clean_scores[dimension] = value
            dimensions.setdefault(dimension, []).append(value)
        if not isinstance(result.finding_codes, tuple):
            raise TypeError("finding_codes debe ser una tupla de códigos.")
        for code in result.finding_codes:
            _validate_name(code, "finding_code")
        results.append({
            "case_id": case.case_id,
            "scores": clean_scores,
            "finding_codes": list(result.finding_codes),
        })

    dimension_sets = {tuple(sorted(item["scores"])) for item in results}
    if len(dimension_sets) != 1:
        raise ValueError("Todos los casos deben usar las mismas dimensiones.")
    summary = {
        dimension: {
            "mean": statistics.fmean(values),
            "minimum": min(values),
            "maximum": max(values),
            "standard_deviation": statistics.pstdev(values),
            "sample_count": len(values),
        }
        for dimension, values in sorted(dimensions.items())
    }
    return {
        "schema": "llm_evaluation_report_v1",
        "evaluator_id": evaluator_id,
        "case_count": len(results),
        "results": results,
        "summary": summary,
        "content_retained": False,
        "human_review_required": True,
        "automated_decision": False,
        "promotion_performed": False,
        "deployment_performed": False,
    }


@dataclass(frozen=True)
class EvidenceAuditEntry:
    """Reviewer/evaluator-supplied audit labels; evidence text is not persisted."""

    case_id: str
    support_status: str
    contradiction_status: str
    evidence_count: int


def build_evidence_audit(entries: Sequence[EvidenceAuditEntry]) -> dict[str, object]:
    """Aggregate explicit audit labels; this function does not infer factuality."""
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence) or not entries:
        raise ValueError("entries debe ser una secuencia no vacía.")
    if any(not isinstance(entry, EvidenceAuditEntry) for entry in entries):
        raise TypeError("Todos los elementos deben ser EvidenceAuditEntry.")
    ids = [entry.case_id for entry in entries]
    if any(not isinstance(item, str) or not item.strip() for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Los case_id deben ser únicos y no vacíos.")
    for entry in entries:
        if not isinstance(entry.support_status, str) or entry.support_status not in _SUPPORT_STATES:
            raise ValueError("support_status no reconocido.")
        if not isinstance(entry.contradiction_status, str) or entry.contradiction_status not in _CONTRADICTION_STATES:
            raise ValueError("contradiction_status no reconocido.")
        if isinstance(entry.evidence_count, bool) or not isinstance(entry.evidence_count, int) or entry.evidence_count < 0:
            raise ValueError("evidence_count debe ser un entero no negativo.")
    support = {state: sum(item.support_status == state for item in entries) for state in sorted(_SUPPORT_STATES)}
    contradictions = {
        state: sum(item.contradiction_status == state for item in entries)
        for state in sorted(_CONTRADICTION_STATES)
    }
    return {
        "schema": "llm_evidence_audit_v1",
        "case_count": len(entries),
        "support_status_counts": support,
        "contradiction_status_counts": contradictions,
        "cases_with_evidence": sum(item.evidence_count > 0 for item in entries),
        "total_evidence_items": sum(item.evidence_count for item in entries),
        "evidence_text_retained": False,
        "factuality_automatically_verified": False,
        "human_review_required": True,
    }


def summarize_run_consistency(
    reports: Sequence[Mapping[str, object]], *, stability_tolerance: float = 0.15
) -> dict[str, object]:
    """Measure score dispersion across repeated runs on identical cases."""
    if isinstance(reports, (str, bytes)) or not isinstance(reports, Sequence) or len(reports) < 2:
        raise ValueError("Se requieren al menos dos informes.")
    if isinstance(stability_tolerance, bool) or not isinstance(stability_tolerance, (int, float)):
        raise ValueError("stability_tolerance debe ser numérico.")
    tolerance = float(stability_tolerance)
    if not math.isfinite(tolerance) or not 0.0 <= tolerance <= 1.0:
        raise ValueError("stability_tolerance debe estar entre 0 y 1.")
    validated = [_validate_report(report) for report in reports]
    evaluator_ids = {item[0] for item in validated}
    if len(evaluator_ids) != 1:
        raise ValueError("Todos los informes deben usar el mismo evaluator_id.")
    reference_ids = set(validated[0][1])
    reference_dimensions = {
        case_id: set(scores) for case_id, scores in validated[0][1].items()
    }
    for _, results in validated[1:]:
        if set(results) != reference_ids:
            raise ValueError("Los informes deben cubrir exactamente los mismos casos.")
        if any(set(results[case_id]) != reference_dimensions[case_id] for case_id in reference_ids):
            raise ValueError("Las dimensiones deben coincidir entre ejecuciones.")

    dimension_values: dict[str, list[float]] = {}
    for dimension in sorted(next(iter(reference_dimensions.values()))):
        means = [
            statistics.fmean(results[case_id][dimension] for case_id in sorted(reference_ids))
            for _, results in validated
        ]
        dimension_values[dimension] = means
    dimensions = {}
    for dimension, values in dimension_values.items():
        spread = max(values) - min(values)
        dimensions[dimension] = {
            "mean_across_runs": statistics.fmean(values),
            "minimum_run_mean": min(values),
            "maximum_run_mean": max(values),
            "range": spread,
            "stable": spread <= tolerance,
        }
    return {
        "schema": "llm_run_consistency_v1",
        "evaluator_id": next(iter(evaluator_ids)),
        "run_count": len(validated),
        "case_count": len(reference_ids),
        "stability_tolerance": tolerance,
        "dimensions": dimensions,
        "consistent": all(item["stable"] for item in dimensions.values()),
        "automated_decision": False,
        "human_review_required": True,
    }


def compare_evaluation_reports(
    baseline: Mapping[str, object], candidate: Mapping[str, object]
) -> dict[str, object]:
    """Compare two evaluator reports on identical cases and dimensions."""
    baseline_id, baseline_results = _validate_report(baseline)
    candidate_id, candidate_results = _validate_report(candidate)
    if baseline_id != candidate_id:
        raise ValueError("Baseline y candidato deben usar el mismo evaluator_id.")
    if set(baseline_results) != set(candidate_results):
        raise ValueError("Baseline y candidato deben cubrir los mismos casos.")
    dimensions = set(next(iter(baseline_results.values())))
    if any(set(scores) != dimensions for scores in baseline_results.values()):
        raise ValueError("Baseline debe usar las mismas dimensiones en todos los casos.")
    if any(set(scores) != dimensions for scores in candidate_results.values()):
        raise ValueError("Candidato debe usar las mismas dimensiones en todos los casos.")
    baseline_means = {
        dimension: statistics.fmean(scores[dimension] for scores in baseline_results.values())
        for dimension in dimensions
    }
    candidate_means = {
        dimension: statistics.fmean(scores[dimension] for scores in candidate_results.values())
        for dimension in dimensions
    }
    return {
        "schema": "llm_evaluation_comparison_v1",
        "evaluator_id": baseline_id,
        "case_count": len(baseline_results),
        "dimensions": {
            dimension: {
                "baseline_mean": baseline_means[dimension],
                "candidate_mean": candidate_means[dimension],
                "delta_candidate_minus_baseline": candidate_means[dimension] - baseline_means[dimension],
            }
            for dimension in sorted(dimensions)
        },
        "human_review_required": True,
        "automated_decision": False,
        "promotion_performed": False,
        "deployment_performed": False,
    }
