import pytest

from core.evaluation_engine import EvaluationEngine
from core.evaluation_policy import EvaluationPolicy, EvaluationPolicyEngine


def test_classification_reports_macro_and_weighted_f1():
    result = EvaluationEngine().evaluar_clasificacion(
        y_real=[0, 0, 0, 0, 1, 1],
        y_pred=[0, 0, 0, 0, 0, 1],
        labels=[0, 1],
        target_names=["majority", "minority"],
        objetivo_f1=0.99,
    )

    assert result.metricas["accuracy"] == pytest.approx(5 / 6)
    assert result.metricas["f1"] == result.metricas["f1_weighted"]
    assert result.metricas["f1_macro"] < result.metricas["f1_weighted"]
    assert "minority" in result.reporte_por_clase
    assert result.matriz_confusion.shape == (2, 2)
    assert result.aprobado is False


def test_classification_rejects_empty_or_mismatched_inputs():
    engine = EvaluationEngine()
    with pytest.raises(ValueError):
        engine.evaluar_clasificacion([], [])
    with pytest.raises(ValueError):
        engine.evaluar_clasificacion([0, 1], [0])


def test_policy_accepts_macro_f1_as_higher_is_better():
    result = EvaluationEngine().evaluar_clasificacion(
        [0, 0, 1, 1], [0, 0, 1, 1], labels=[0, 1]
    )
    policy = EvaluationPolicy(
        nombre="emotion-v2",
        metricas_minimas={"f1_macro": 0.90, "balanced_accuracy": 0.90},
        metricas_criticas=["f1_macro"],
    )

    decision = EvaluationPolicyEngine().evaluar(result, policy)
    assert decision.estado == "aprobado"


def test_policy_rejects_candidate_below_critical_macro_f1():
    result = EvaluationEngine().evaluar_clasificacion(
        [0, 0, 0, 1, 1], [0, 0, 0, 0, 1], labels=[0, 1]
    )
    policy = EvaluationPolicy(
        nombre="emotion-v2",
        metricas_minimas={"f1_macro": 0.80},
        metricas_criticas=["f1_macro"],
    )

    decision = EvaluationPolicyEngine().evaluar(result, policy)
    assert decision.estado == "rechazado"


def test_policy_keeps_custom_metrics_higher_is_better():
    result = EvaluationEngine().evaluar_clasificacion([0, 1], [0, 1])
    policy = EvaluationPolicy(nombre="custom", metricas_minimas={"custom_score": 0.5})
    decision = EvaluationPolicyEngine().evaluar(result, policy)
    assert decision.estado == "mejorar"


def test_empty_policy_never_approves_by_vacuous_truth():
    result = EvaluationEngine().evaluar_clasificacion([0, 1], [0, 1])
    policy = EvaluationPolicy(nombre="empty")
    decision = EvaluationPolicyEngine().evaluar(result, policy)

    assert decision.estado == "mejorar"
    assert decision.metricas_cumplidas == {}


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), "invalid"])
def test_policy_rejects_non_finite_or_non_numeric_metrics(bad_value):
    result = type("Result", (), {"metricas": {"f1_macro": bad_value}})()
    policy = EvaluationPolicy(
        nombre="emotion-v2",
        metricas_minimas={"f1_macro": 0.5},
        metricas_criticas=["f1_macro"],
    )

    decision = EvaluationPolicyEngine().evaluar(result, policy)
    assert decision.estado == "rechazado"
    assert decision.metricas_cumplidas["f1_macro"] is False


def test_policy_rejects_non_finite_thresholds():
    result = type("Result", (), {"metricas": {"f1_macro": 0.9}})()
    policy = EvaluationPolicy(nombre="invalid", metricas_minimas={"f1_macro": float("nan")})

    with pytest.raises(ValueError):
        EvaluationPolicyEngine().evaluar(result, policy)


from core.checkpoint_selection import is_better_checkpoint


def test_checkpoint_selection_prefers_higher_macro_f1():
    assert is_better_checkpoint(0.62, 0.60, 0.9, 0.8, primary_mode="max")


def test_checkpoint_selection_uses_validation_loss_as_tiebreaker():
    assert is_better_checkpoint(0.60, 0.60, 0.8, 0.9, primary_mode="max", secondary_mode="min")


def test_checkpoint_selection_supports_legacy_validation_loss_mode():
    assert is_better_checkpoint(0.7, 0.8, 0.6, 0.5, primary_mode="min", secondary_mode="max")


def test_checkpoint_selection_rejects_non_finite_values():
    assert not is_better_checkpoint(float("nan"), 0.5, 0.2, 0.3)


def test_checkpoint_selection_accepts_first_finite_candidate():
    assert is_better_checkpoint(
        0.0, float("-inf"), 0.8, float("inf"),
        primary_mode="max", secondary_mode="min",
    )


def test_legacy_approved_flag_keeps_weighted_f1_semantics():
    result = EvaluationEngine().evaluar_clasificacion(
        [0] * 9 + [1],
        [0] * 10,
        objetivo_f1=0.80,
        labels=[0, 1],
        target_names=["majority", "minority"],
    )

    assert result.metricas["f1_weighted"] >= 0.80
    assert result.metricas["f1_macro"] < 0.80
    assert result.aprobado is True
