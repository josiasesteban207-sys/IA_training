"""Policy gate for supervised model promotion."""

from dataclasses import dataclass, field
from typing import Any


_HIGHER_IS_BETTER = {
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "f1_macro",
    "f1_weighted",
    "r2",
}
_LOWER_IS_BETTER = {"mae", "mse", "rmse"}


@dataclass
class EvaluationPolicy:
    nombre: str
    metricas_minimas: dict[str, float] = field(default_factory=dict)
    metricas_criticas: list[str] = field(default_factory=list)


@dataclass
class PolicyResult:
    estado: str
    metricas_cumplidas: dict[str, bool]
    recomendaciones: list[str] = field(default_factory=list)


class EvaluationPolicyEngine:
    """Reject candidates that miss any declared critical metric."""

    def evaluar(self, resultado: Any, politica: EvaluationPolicy) -> PolicyResult:
        metrics = resultado.metricas
        passed: dict[str, bool] = {}
        recommendations: list[str] = []

        for name, threshold in politica.metricas_minimas.items():
            value = metrics.get(name)
            if value is None:
                passed[name] = False
                recommendations.append(f"No se encontró la métrica '{name}'.")
                continue
            if name in _LOWER_IS_BETTER:
                passed[name] = value <= threshold
            elif name in _HIGHER_IS_BETTER:
                passed[name] = value >= threshold
            else:
                raise ValueError(f"Métrica sin dirección configurada: {name}")

        failed_critical = [
            name for name in politica.metricas_criticas if not passed.get(name, False)
        ]
        if failed_critical:
            state = "rechazado"
            recommendations.append(
                "Métricas críticas fallidas: " + ", ".join(failed_critical)
            )
        elif all(passed.values()):
            state = "aprobado"
            recommendations.append("El modelo cumple todos los objetivos.")
        else:
            state = "mejorar"
            recommendations.append("El modelo cumple algunos objetivos, pero necesita mejoras.")

        return PolicyResult(state, passed, recommendations)
