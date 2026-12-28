"""Append-only, hash-linked persistence for sanitized LLM evaluation reports."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from core.llm.semantic_evaluation import _validate_name, _validate_report

_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")


def _canonical_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_report(report: Mapping[str, object]) -> dict[str, Any]:
    if report.get("schema") != "llm_evaluation_report_v1":
        raise ValueError("schema de informe no reconocido.")
    evaluator_id, normalized = _validate_report(report)
    raw_results = report["results"]
    results = []
    for item in raw_results:
        case_id = item["case_id"]
        if not isinstance(case_id, str) or not _ID_PATTERN.fullmatch(case_id):
            raise ValueError("case_id debe ser un identificador controlado.")
        findings = item.get("finding_codes", [])
        if not isinstance(findings, list):
            raise ValueError("finding_codes debe ser una lista de códigos.")
        for code in findings:
            _validate_name(code, "finding_code")
        results.append({
            "case_id": item["case_id"],
            "scores": normalized[item["case_id"]],
            "finding_codes": list(findings),
        })

    dimensions: dict[str, list[float]] = {}
    for item in results:
        for name, score in item["scores"].items():
            dimensions.setdefault(name, []).append(score)
    summary = {
        name: {
            "mean": sum(values) / len(values),
            "minimum": min(values),
            "maximum": max(values),
            "standard_deviation": (
                sum((value - sum(values) / len(values)) ** 2 for value in values)
                / len(values)
            ) ** 0.5,
            "sample_count": len(values),
        }
        for name, values in sorted(dimensions.items())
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


class EvaluationHistoryStore:
    """Persist numeric evaluation metadata; prompts and generated text are excluded.

    The JSONL chain detects accidental edits, deletion, reordering and truncation
    when verified against a trusted head hash. It is not tamper-proof storage:
    an attacker able to rewrite the entire file can rebuild the chain.
    Concurrent writers must be externally serialized.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    raise ValueError(f"Línea vacía en historial: {line_number}.")
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"JSON inválido en línea {line_number}.") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"Registro inválido en línea {line_number}.")
                records.append(record)
        return records

    def verify(self, *, expected_head_hash: str | None = None) -> bool:
        previous = None
        records = self.records()
        for record in records:
            supplied_hash = record.get("record_hash")
            payload = {key: value for key, value in record.items() if key != "record_hash"}
            if record.get("schema") != "llm_evaluation_history_v1":
                return False
            if record.get("previous_record_hash") != previous:
                return False
            if not isinstance(supplied_hash, str) or len(supplied_hash) != 64:
                return False
            try:
                calculated_hash = _canonical_hash(payload)
            except (TypeError, ValueError):
                return False
            if calculated_hash != supplied_hash:
                return False
            previous = supplied_hash
        if expected_head_hash is not None and previous != expected_head_hash:
            return False
        return True

    def append(
        self,
        report: Mapping[str, object],
        *,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        normalized = _normalize_report(report)
        identifier = run_id or str(uuid4())
        if not isinstance(identifier, str) or not _ID_PATTERN.fullmatch(identifier):
            raise ValueError("run_id debe ser un identificador controlado de hasta 128 caracteres.")
        records = self.records()
        if not self.verify():
            raise ValueError("El historial existente no supera la verificación de integridad.")
        if any(item.get("run_id") == identifier for item in records):
            raise ValueError("run_id ya existe en el historial.")

        record = {
            "schema": "llm_evaluation_history_v1",
            "run_id": identifier,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "evaluator_id": normalized["evaluator_id"],
            "case_count": normalized["case_count"],
            "results": normalized["results"],
            "summary": normalized["summary"],
            "content_retained": False,
            "human_review_required": True,
            "automated_decision": False,
            "previous_record_hash": records[-1]["record_hash"] if records else None,
        }
        record["record_hash"] = _canonical_hash(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(
            record, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        ) + "\n"
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            import os
            os.fsync(stream.fileno())
        return record



def summarize_evaluation_trends(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize score movement across stored runs with identical evaluator/cases."""
    if not isinstance(records, list) or len(records) < 2:
        raise ValueError("Se requieren al menos dos registros de historial.")
    evaluator_ids = {item.get("evaluator_id") for item in records}
    if len(evaluator_ids) != 1:
        raise ValueError("Las ejecuciones deben usar el mismo evaluador.")
    case_sets = [
        {row.get("case_id") for row in item.get("results", [])}
        for item in records
    ]
    if any(case_set != case_sets[0] for case_set in case_sets[1:]):
        raise ValueError("Las ejecuciones deben cubrir exactamente los mismos casos.")
    per_run: list[dict[str, float]] = []
    expected_dimensions = None
    for record in records:
        rows = record.get("results")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Cada registro debe contener resultados.")
        dimension_sets = [set(row.get("scores", {})) for row in rows]
        if not dimension_sets[0] or any(item != dimension_sets[0] for item in dimension_sets[1:]):
            raise ValueError("Las dimensiones deben coincidir en cada ejecución.")
        if expected_dimensions is None:
            expected_dimensions = dimension_sets[0]
        elif dimension_sets[0] != expected_dimensions:
            raise ValueError("Las dimensiones deben coincidir entre ejecuciones.")
        per_run.append({
            dimension: sum(float(row["scores"][dimension]) for row in rows) / len(rows)
            for dimension in sorted(dimension_sets[0])
        })
    dimensions = {}
    for dimension in per_run[0]:
        values = [run[dimension] for run in per_run]
        dimensions[dimension] = {
            "first_run_mean": values[0],
            "latest_run_mean": values[-1],
            "delta_first_to_latest": values[-1] - values[0],
            "mean_across_runs": sum(values) / len(values),
            "minimum_run_mean": min(values),
            "maximum_run_mean": max(values),
            "range": max(values) - min(values),
        }
    return {
        "schema": "llm_evaluation_trends_v1",
        "evaluator_id": next(iter(evaluator_ids)),
        "run_count": len(records),
        "case_count": len(case_sets[0]),
        "dimensions": dimensions,
        "human_review_required": True,
        "automated_decision": False,
    }


def build_evaluation_reproducibility_fingerprint(
    *,
    model_fingerprint: str,
    dataset_fingerprint: str,
    evaluator_version: str,
    configuration: Mapping[str, Any],
) -> dict[str, str]:
    """Create a reproducibility key without persisting raw configuration values."""
    import re

    digest_pattern = re.compile(r"^(?:sha256:)?[a-f0-9]{64}$")
    for label, value in (
        ("model_fingerprint", model_fingerprint),
        ("dataset_fingerprint", dataset_fingerprint),
    ):
        if not isinstance(value, str) or not digest_pattern.fullmatch(value):
            raise ValueError(f"{label} debe ser un SHA-256 hexadecimal.")
    if not isinstance(evaluator_version, str) or not evaluator_version.strip() or len(evaluator_version) > 128:
        raise ValueError("evaluator_version debe ser texto no vacío de hasta 128 caracteres.")
    if not isinstance(configuration, Mapping):
        raise TypeError("configuration debe ser un mapping.")
    configuration_hash = _canonical_hash(configuration)
    payload = {
        "schema": "llm_evaluation_reproducibility_v1",
        "model_fingerprint": model_fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
        "evaluator_version": evaluator_version,
        "configuration_fingerprint": configuration_hash,
    }
    return {**payload, "reproducibility_fingerprint": _canonical_hash(payload)}


def build_evaluation_quality_snapshot(
    store: EvaluationHistoryStore,
    governance_records: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Combine history integrity, run trends and governance-record verification."""
    from core.llm.evaluation_governance import verify_governance_record

    if not isinstance(store, EvaluationHistoryStore):
        raise TypeError("store debe ser EvaluationHistoryStore.")
    if not isinstance(governance_records, list):
        raise TypeError("governance_records debe ser una lista.")
    history_records = store.records()
    history_valid = store.verify()
    governance_validity = [verify_governance_record(item) for item in governance_records]
    decisions = [
        item.get("decision") if valid else "invalid_record"
        for item, valid in zip(governance_records, governance_validity)
    ]
    return {
        "schema": "llm_evaluation_quality_snapshot_v1",
        "history_record_count": len(history_records),
        "history_integrity_valid": history_valid,
        "governance_record_count": len(governance_records),
        "governance_integrity_valid_count": sum(governance_validity),
        "governance_integrity_invalid_count": len(governance_validity) - sum(governance_validity),
        "governance_decision_counts": {
            decision: decisions.count(decision) for decision in sorted(set(decisions))
        },
        "trends": (
            summarize_evaluation_trends(history_records)
            if history_valid and len(history_records) >= 2 else None
        ),
        "human_review_required": True,
        "automated_decision": False,
        "promotion_performed": False,
        "deployment_performed": False,
    }
