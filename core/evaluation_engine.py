"""Evaluation primitives for classification and regression tasks."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvaluationResult:
    tarea: str
    metricas: dict[str, Any] = field(default_factory=dict)
    matriz_confusion: Any | None = None
    aprobado: bool = False
    recomendaciones: list[str] = field(default_factory=list)
    reporte_por_clase: dict[str, Any] = field(default_factory=dict)


class EvaluationEngine:
    """Compute metrics without hiding class-level weaknesses."""

    def evaluar_clasificacion(
        self,
        y_real,
        y_pred,
        objetivo_f1: float = 0.90,
        labels=None,
        target_names=None,
    ) -> EvaluationResult:
        try:
            from sklearn.metrics import (
                accuracy_score,
                balanced_accuracy_score,
                classification_report,
                confusion_matrix,
                f1_score,
                precision_score,
                recall_score,
            )
        except ImportError as error:
            raise RuntimeError("Scikit-learn no está instalado.") from error

        if len(y_real) == 0 or len(y_pred) == 0:
            raise ValueError("Las listas de etiquetas no pueden estar vacías.")
        if len(y_real) != len(y_pred):
            raise ValueError("y_real e y_pred deben tener la misma longitud.")
        if labels is not None and target_names is not None:
            if len(labels) != len(target_names):
                raise ValueError("labels y target_names deben tener igual longitud.")

        accuracy = accuracy_score(y_real, y_pred)
        precision_weighted = precision_score(
            y_real, y_pred, average="weighted", zero_division=0, labels=labels
        )
        recall_weighted = recall_score(
            y_real, y_pred, average="weighted", zero_division=0, labels=labels
        )
        f1_weighted = f1_score(
            y_real, y_pred, average="weighted", zero_division=0, labels=labels
        )
        f1_macro = f1_score(
            y_real, y_pred, average="macro", zero_division=0, labels=labels
        )
        balanced_accuracy = balanced_accuracy_score(y_real, y_pred)
        matrix = confusion_matrix(y_real, y_pred, labels=labels)
        report = classification_report(
            y_real,
            y_pred,
            labels=labels,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        )

        metrics = {
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_accuracy),
            "precision": float(precision_weighted),
            "recall": float(recall_weighted),
            "f1": float(f1_weighted),
            "f1_weighted": float(f1_weighted),
            "f1_macro": float(f1_macro),
        }
        # Compatibilidad: aprobado conserva el criterio histórico de F1 ponderado.
        # La promoción equilibrada debe hacerse con EvaluationPolicyEngine y f1_macro.
        recommendations = []
        if f1_weighted >= objetivo_f1:
            approved = True
            recommendations.append("El modelo alcanzó el objetivo histórico de F1 ponderado.")
        else:
            approved = False
            recommendations.append(
                "El modelo no alcanzó el objetivo de F1 ponderado; revisar los datos "
                "y el rendimiento por clase."
            )

        if f1_weighted - f1_macro >= 0.10:
            recommendations.append(
                "Existe una brecha relevante entre F1 ponderado y macro F1; "
                "algunas clases pueden estar rindiendo bastante peor."
            )
        if precision_weighted < recall_weighted:
            recommendations.append(
                "La precisión ponderada es inferior al recall; revisar falsos positivos."
            )
        elif recall_weighted < precision_weighted:
            recommendations.append(
                "El recall ponderado es inferior a la precisión; revisar falsos negativos."
            )

        return EvaluationResult(
            tarea="clasificacion",
            metricas=metrics,
            matriz_confusion=matrix,
            aprobado=approved,
            recomendaciones=recommendations,
            reporte_por_clase=report,
        )

    def evaluar_regresion(self, y_real, y_pred, objetivo_r2: float = 0.80):
        try:
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        except ImportError as error:
            raise RuntimeError("Scikit-learn no está instalado.") from error

        mae = mean_absolute_error(y_real, y_pred)
        mse = mean_squared_error(y_real, y_pred)
        rmse = mse ** 0.5
        r2 = r2_score(y_real, y_pred)
        recommendations = (
            ["El modelo alcanzó el objetivo de R²."]
            if r2 >= objetivo_r2
            else [
                "El modelo no alcanzó el objetivo de R².",
                "Revisar las variables, los datos o el modelo utilizado.",
            ]
        )
        return EvaluationResult(
            tarea="regresion",
            metricas={
                "mae": float(mae),
                "mse": float(mse),
                "rmse": float(rmse),
                "r2": float(r2),
            },
            aprobado=r2 >= objetivo_r2,
            recomendaciones=recommendations,
        )
