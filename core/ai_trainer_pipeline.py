"""Pipeline de entrenamiento para tareas tabulares ML/DL.

El entrenamiento de imágenes FER-2013 tiene su entrada especializada en
train_facial_emotion.py para asegurar el preprocesamiento y la exportación ONNX.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.evaluation_engine import EvaluationEngine
from core.ml_training_engine import MLTrainingEngine
from core.pytorch_training_engine import PyTorchTrainingEngine
from core.task_type_router import TaskTypeRouter


class AITrainerPipeline:
    def __init__(self) -> None:
        self.ml_training_engine = MLTrainingEngine()
        self.pytorch_training_engine = PyTorchTrainingEngine()
        self.evaluation_engine = EvaluationEngine()
        self.task_router = TaskTypeRouter()

    @staticmethod
    def _registrar_experimento(
        tarea: str,
        modelo: Any,
        metricas: dict[str, Any],
        parametros: dict[str, Any],
        train_size: int,
        test_size: int,
    ) -> str | None:
        try:
            from core.experiment_tracker import ExperimentTracker

            root = Path(__file__).resolve().parents[1]
            record = ExperimentTracker(
                root / "runs" / "experiments.jsonl"
            ).registrar(
                tarea=tarea,
                modelo=type(modelo).__name__,
                dataset=f"memoria:{train_size} train + {test_size} test",
                metricas=metricas,
                parametros=parametros,
            )
            return record["id"]
        except Exception:
            # El fallo del registro no invalida un entrenamiento ya completado.
            return None

    def ejecutar_ml(
        self,
        tipo_tarea: str,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        y_test: Any,
        modelo: Any | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        tarea = self.task_router.obtener(tipo_tarea)
        if tarea.tipo_evaluacion not in {"clasificacion", "regresion"}:
            raise ValueError(f"ML no soporta la tarea: {tipo_tarea}")

        resultado = self.ml_training_engine.entrenar(
            tipo_tarea=tipo_tarea, X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test, modelo=modelo,
        )
        if tipo_tarea == "clasificacion":
            evaluacion = self.evaluation_engine.evaluar_clasificacion(y_test, resultado.predicciones)
        else:
            evaluacion = self.evaluation_engine.evaluar_regresion(y_test, resultado.predicciones)
        metrics = dict(evaluacion.metricas)
        metrics["aprobado"] = bool(evaluacion.aprobado)
        experiment_id = self._registrar_experimento(
            tarea=tipo_tarea,
            modelo=resultado.modelo,
            metricas=metrics,
            parametros={"train_samples": len(X_train), "test_samples": len(X_test)},
            train_size=len(X_train),
            test_size=len(X_test),
        )
        return {
            "estado": "completado",
            "experiment_id": experiment_id,
            "modelo": resultado.modelo,
            "predicciones": resultado.predicciones,
            "metricas": evaluacion.metricas,
            "aprobado": evaluacion.aprobado,
            "recomendaciones": evaluacion.recomendaciones,
        }

    def ejecutar_dl(
        self,
        modelo: Any,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        y_test: Any,
        epochs: int = 10,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        callback_progreso: Any | None = None,
        mixed_precision: bool | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        resultado = self.pytorch_training_engine.entrenar(
            modelo=modelo, X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test, epochs=epochs,
            learning_rate=learning_rate, batch_size=batch_size,
            callback_progreso=callback_progreso,
            mixed_precision=mixed_precision,
        )
        evaluacion = self.evaluation_engine.evaluar_clasificacion(
            y_test, resultado.predicciones
        )
        metrics = dict(evaluacion.metricas)
        metrics["aprobado"] = bool(evaluacion.aprobado)
        experiment_id = self._registrar_experimento(
            tarea="clasificacion",
            modelo=resultado.modelo,
            metricas=metrics,
            parametros={
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "mixed_precision": resultado.precision_mixta,
                "device": resultado.dispositivo,
            },
            train_size=len(X_train),
            test_size=len(X_test),
        )
        return {
            "estado": resultado.estado,
            "experiment_id": experiment_id,
            "modelo": resultado.modelo,
            "predicciones": resultado.predicciones,
            "historial": resultado.historial,
            "dispositivo": resultado.dispositivo,
            "precision_mixta": resultado.precision_mixta,
            "metricas": evaluacion.metricas,
            "aprobado": evaluacion.aprobado,
            "recomendaciones": evaluacion.recomendaciones,
        }

    def entrenar(self, modo: str, **kwargs: Any) -> dict[str, Any]:
        modo_normalizado = modo.strip().lower()
        if modo_normalizado in {"ml", "machine_learning"}:
            return self.ejecutar_ml(**kwargs)
        if modo_normalizado in {"dl", "deep_learning"}:
            return self.ejecutar_dl(**kwargs)
        if modo_normalizado in {"hybrid", "hibrido", "híbrido"}:
            raise NotImplementedError(
                "El modo híbrido no está integrado de forma fiable todavía. "
                "Entrena y evalúa ML y DL por separado antes de combinarlos."
            )
        raise ValueError(f"Modo no soportado: {modo}")
