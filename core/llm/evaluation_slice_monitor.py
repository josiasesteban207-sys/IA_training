"""Longitudinal monitoring for aggregate LLM evaluation slice reports.

Only caller-supplied aggregate means and sample counts are retained. This
module detects changes worth reviewing; it does not infer causes or decide
whether a model is safe, fair, approved, or ready to deploy.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

_RUN_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")
_GROUP_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_. -]{0,63}$")
_DIMENSION_ID = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} debe ser numérico.")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{label} debe ser finito y estar entre 0 y 1.")
    return number


def build_evaluation_slice_snapshot(
    report: Mapping[str, Any],
    *,
    run_id: str,
    evaluator_id: str,
) -> dict[str, Any]:
    """Create a compact, content-free snapshot from analyze_evaluation_slices."""
    if not isinstance(report, Mapping) or report.get("schema") != "llm_evaluation_slices_v1":
        raise ValueError("report debe ser un informe llm_evaluation_slices_v1.")
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id debe ser un identificador controlado.")
    if not isinstance(evaluator_id, str) or not _RUN_ID.fullmatch(evaluator_id):
        raise ValueError("evaluator_id debe ser un identificador controlado.")
    means: dict[str, dict[str, float]] = {}
    dimensions = report.get("dimensions")
    if not isinstance(dimensions, Mapping) or not dimensions:
        raise ValueError("El informe debe contener dimensiones.")
    for dimension, detail in dimensions.items():
        if not isinstance(dimension, str) or not _DIMENSION_ID.fullmatch(dimension):
            raise ValueError("Nombre de dimensión inválido.")
        if not isinstance(detail, Mapping) or not isinstance(detail.get("group_means"), Mapping):
            raise ValueError("Cada dimensión debe contener group_means.")
        group_means = detail["group_means"]
        if len(group_means) < 2:
            raise ValueError("Cada dimensión debe contener al menos dos grupos.")
        means[dimension] = {}
        for group, value in group_means.items():
            if not isinstance(group, str) or not _GROUP_ID.fullmatch(group):
                raise ValueError("Etiqueta de grupo inválida.")
            means[dimension][group] = _finite_number(value, f"{dimension}.{group}")
    counts = report.get("group_sample_counts")
    if not isinstance(counts, Mapping) or set(counts) != set(next(iter(means.values()))):
        raise ValueError("group_sample_counts no coincide con los grupos.")
    normalized_counts: dict[str, int] = {}
    for group, count in counts.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("Cada tamaño de grupo debe ser un entero no negativo.")
        normalized_counts[group] = count
    groups = set(normalized_counts)
    if any(set(group_means) != groups for group_means in means.values()):
        raise ValueError("Los grupos deben coincidir entre dimensiones.")
    return {
        "schema": "llm_evaluation_slice_snapshot_v1",
        "run_id": run_id,
        "evaluator_id": evaluator_id,
        "group_sample_counts": normalized_counts,
        "dimensions": means,
        "content_retained": False,
        "personal_data_retained": False,
    }


def _validate_snapshots(
    snapshots: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[str], list[str]]:
    if isinstance(snapshots, (str, bytes)) or not isinstance(snapshots, Sequence) or not snapshots:
        raise ValueError("snapshots debe ser una secuencia no vacía.")
    normalized = list(snapshots)
    if any(not isinstance(item, Mapping) for item in normalized):
        raise TypeError("Cada snapshot debe ser un mapping.")
    run_ids: set[str] = set()
    evaluator_ids: set[str] = set()
    expected_groups: set[str] | None = None
    expected_dimensions: set[str] | None = None
    for snapshot in normalized:
        if snapshot.get("schema") != "llm_evaluation_slice_snapshot_v1":
            raise ValueError("schema de snapshot no reconocido.")
        run_id = snapshot.get("run_id")
        evaluator_id = snapshot.get("evaluator_id")
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id) or run_id in run_ids:
            raise ValueError("run_id inválido o duplicado.")
        if not isinstance(evaluator_id, str) or not _RUN_ID.fullmatch(evaluator_id):
            raise ValueError("evaluator_id inválido.")
        run_ids.add(run_id)
        evaluator_ids.add(evaluator_id)
        dimensions = snapshot.get("dimensions")
        counts = snapshot.get("group_sample_counts")
        if not isinstance(dimensions, Mapping) or not dimensions or not isinstance(counts, Mapping):
            raise ValueError("Snapshot incompleto.")
        groups = set(counts)
        names = set(dimensions)
        if len(groups) < 2 or not names:
            raise ValueError("Cada snapshot requiere al menos dos grupos y una dimensión.")
        if expected_groups is None:
            expected_groups, expected_dimensions = groups, names
        elif groups != expected_groups or names != expected_dimensions:
            raise ValueError("Los grupos y dimensiones deben permanecer iguales entre ejecuciones.")
        for group, count in counts.items():
            if not isinstance(group, str) or not _GROUP_ID.fullmatch(group):
                raise ValueError("Etiqueta de grupo inválida.")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("Tamaño de grupo inválido.")
        for dimension, group_means in dimensions.items():
            if not isinstance(dimension, str) or not _DIMENSION_ID.fullmatch(dimension):
                raise ValueError("Dimensión inválida.")
            if not isinstance(group_means, Mapping) or set(group_means) != groups:
                raise ValueError("Medias por grupo incompletas.")
            for group, value in group_means.items():
                _finite_number(value, f"{dimension}.{group}")
    if len(evaluator_ids) != 1:
        raise ValueError("Las ejecuciones deben usar el mismo evaluador.")
    return normalized, sorted(expected_groups or []), sorted(expected_dimensions or [])


def monitor_evaluation_slice_trends(
    snapshots: Sequence[Mapping[str, Any]],
    *,
    minimum_runs: int = 3,
    minimum_group_samples: int = 5,
    maximum_group_mean_shift: float = 0.05,
    maximum_disparity_growth: float = 0.05,
) -> dict[str, Any]:
    """Detect meaningful aggregate movement across ordered evaluation runs.

    The caller must supply snapshots in chronological order. A signal requires
    a latest-versus-first change beyond a configured threshold. Intermediate
    spikes are surfaced as watch signals. No statistical causation is inferred.
    """
    if isinstance(minimum_runs, bool) or not isinstance(minimum_runs, int) or minimum_runs < 2:
        raise ValueError("minimum_runs debe ser un entero >= 2.")
    if isinstance(minimum_group_samples, bool) or not isinstance(minimum_group_samples, int) or minimum_group_samples < 2:
        raise ValueError("minimum_group_samples debe ser un entero >= 2.")
    group_shift_limit = _finite_number(maximum_group_mean_shift, "maximum_group_mean_shift")
    disparity_limit = _finite_number(maximum_disparity_growth, "maximum_disparity_growth")
    rows, groups, dimensions = _validate_snapshots(snapshots)
    sample_adequate = all(
        snapshot["group_sample_counts"][group] >= minimum_group_samples
        for snapshot in rows for group in groups
    )
    run_count = len(rows)
    dimension_reports: dict[str, Any] = {}
    alert_codes: list[str] = []

    for dimension in dimensions:
        group_reports: dict[str, Any] = {}
        for group in groups:
            values = [float(row["dimensions"][dimension][group]) for row in rows]
            delta = values[-1] - values[0]
            largest_step = max(
                (abs(values[index] - values[index - 1]) for index in range(1, len(values))),
                default=0.0,
            )
            slope = (values[-1] - values[0]) / (run_count - 1)
            if abs(delta) > group_shift_limit:
                status = "drift_signal"
                alert_codes.append(f"group_shift:{dimension}:{group}")
            elif largest_step > group_shift_limit:
                status = "watch"
                alert_codes.append(f"group_spike:{dimension}:{group}")
            else:
                status = "stable"
            group_reports[group] = {
                "first_run_mean": values[0],
                "latest_run_mean": values[-1],
                "delta_first_to_latest": delta,
                "mean_step": slope,
                "largest_absolute_step": largest_step,
                "status": status,
            }

        disparity_values = [
            max(
                float(row["dimensions"][dimension][left])
                - float(row["dimensions"][dimension][right])
                for left in groups for right in groups if left != right
            )
            for row in rows
        ]
        disparity_growth = disparity_values[-1] - disparity_values[0]
        if disparity_growth > disparity_limit:
            disparity_status = "disparity_growth_signal"
            alert_codes.append(f"disparity_growth:{dimension}")
        elif max(disparity_values) - min(disparity_values) > disparity_limit:
            disparity_status = "watch"
            alert_codes.append(f"disparity_volatility:{dimension}")
        else:
            disparity_status = "stable"
        dimension_reports[dimension] = {
            "groups": group_reports,
            "first_run_maximum_gap": disparity_values[0],
            "latest_run_maximum_gap": disparity_values[-1],
            "disparity_growth": disparity_growth,
            "disparity_status": disparity_status,
        }

    if run_count < minimum_runs or not sample_adequate:
        overall_status = "insufficient_evidence"
    elif any(item["disparity_status"] == "disparity_growth_signal" for item in dimension_reports.values()) or any(
        group["status"] == "drift_signal"
        for item in dimension_reports.values() for group in item["groups"].values()
    ):
        overall_status = "drift_signal"
    elif alert_codes:
        overall_status = "watch"
    else:
        overall_status = "stable"

    return {
        "schema": "llm_evaluation_slice_monitor_v1",
        "evaluator_id": rows[0]["evaluator_id"],
        "run_count": run_count,
        "minimum_runs": minimum_runs,
        "group_count": len(groups),
        "group_sample_counts_latest": dict(rows[-1]["group_sample_counts"]),
        "sample_adequate": sample_adequate,
        "overall_status": overall_status,
        "dimensions": dimension_reports,
        "alert_codes": sorted(alert_codes),
        "chronological_order_assumed": True,
        "causation_established": False,
        "automated_decision": False,
        "human_review_required": True,
        "raw_prompts_or_responses_retained": False,
        "personal_data_retained": False,
    }
