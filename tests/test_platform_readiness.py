from datetime import datetime, timezone

import pytest

from core.platform_readiness import (
    ComponentCheck,
    evaluate_platform_readiness,
)


STAMP = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)


def test_all_ready_components_produce_ready_report():
    report = evaluate_platform_readiness(
        [
            ComponentCheck("training", "ready"),
            ComponentCheck("evaluation", "ready"),
            ComponentCheck("governance", "ready"),
        ],
        checked_at=STAMP,
    )

    assert report.status == "ready"
    assert report.total_components == 3
    assert report.ready_components == 3
    assert report.required_blockers == ()
    assert report.warnings == ()


def test_required_unavailable_component_blocks_readiness():
    report = evaluate_platform_readiness(
        [
            ComponentCheck("training", "ready"),
            ComponentCheck("durable_workflows", "unavailable", required=True),
        ],
        checked_at=STAMP,
    )

    assert report.status == "blocked"
    assert report.required_blockers == ("durable_workflows",)


def test_optional_unavailable_component_is_warning_not_blocker():
    report = evaluate_platform_readiness(
        [
            ComponentCheck("training", "ready"),
            ComponentCheck("remote_runtime", "unavailable", required=False),
        ],
        checked_at=STAMP,
    )

    assert report.status == "degraded"
    assert report.required_blockers == ()
    assert report.warnings == ("remote_runtime",)


def test_degraded_component_marks_report_degraded():
    report = evaluate_platform_readiness(
        [ComponentCheck("llm_judging", "degraded", detail="provider not configured")],
        checked_at=STAMP,
    )

    assert report.status == "degraded"
    assert report.degraded_components == 1


def test_empty_inventory_is_blocked():
    report = evaluate_platform_readiness([], checked_at=STAMP)

    assert report.status == "blocked"
    assert report.total_components == 0


def test_report_is_order_independent_and_reproducible():
    first = evaluate_platform_readiness(
        [ComponentCheck("zeta", "ready"), ComponentCheck("alpha", "ready")],
        checked_at=STAMP,
    )
    second = evaluate_platform_readiness(
        [ComponentCheck("alpha", "ready"), ComponentCheck("zeta", "ready")],
        checked_at=STAMP,
    )

    assert first.components == second.components
    assert first.report_hash == second.report_hash


def test_duplicate_component_is_rejected():
    with pytest.raises(ValueError, match="duplicado"):
        evaluate_platform_readiness(
            [ComponentCheck("training", "ready"), ComponentCheck("training", "ready")],
            checked_at=STAMP,
        )


def test_invalid_component_status_is_rejected():
    with pytest.raises(ValueError, match="status"):
        ComponentCheck("training", "unknown")


def test_naive_timestamp_is_rejected():
    with pytest.raises(ValueError, match="zona horaria"):
        evaluate_platform_readiness(
            [ComponentCheck("training", "ready")],
            checked_at=datetime(2026, 12, 28, 12, 0),
        )
