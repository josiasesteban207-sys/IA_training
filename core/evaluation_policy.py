"""Policy gate for supervised model promotion."""

from dataclasses import dataclass, field
from math import isfinite
from typing import Any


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
            try:
                valid_threshold = isfinite(float(threshold))
            except (TypeError, ValueError):
                valid_threshold = False
            if not valid_threshold:
                raise ValueError(
                    f"El umbral de la métrica '{name}' debe ser un número finito."
                )

            value = metrics.get(name)
            if value is None:
                passed[name] = False
                recommendations.append(f"No se encontró la métrica '{name}'.")
                continue

            try:
                valid_value = isfinite(float(value))
            except (TypeError, ValueError):
                valid_value = False
            if not valid_value:
                passed[name] = False
                recommendations.append(
                    f"La métrica '{name}' no contiene un valor numérico finito."
                )
                continue

            numeric_value = float(value)
            numeric_threshold = float(threshold)
            passed[name] = (
                numeric_value <= numeric_threshold
                if name in _LOWER_IS_BETTER
                else numeric_value >= numeric_threshold
            )

        failed_critical = [
            name for name in politica.metricas_criticas if not passed.get(name, False)
        ]
        if failed_critical:
            state = "rechazado"
            recommendations.append(
                "Métricas críticas fallidas: " + ", ".join(failed_critical)
            )
        elif not passed:
            state = "mejorar"
            recommendations.append(
                "La política no define métricas mínimas; no se puede aprobar "
                "un modelo sin criterios de evaluación."
            )
        elif all(passed.values()):
            state = "aprobado"
            recommendations.append("El modelo cumple todos los objetivos.")
        else:
            state = "mejorar"
            recommendations.append(
                "El modelo cumple algunos objetivos, pero necesita mejoras."
            )

        return PolicyResult(state, passed, recommendations)
