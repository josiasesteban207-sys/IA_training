"""Conservative training decisions based on observed resource capacity."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


@dataclass
class TrainingDecision:
    tipo_entrenamiento: str
    estrategia: str
    framework: str
    dispositivo: str
    confianza: float
    motivo: str
    recomendaciones: list[str] = field(default_factory=list)


class TrainingDecisionEngine:
    """Advisory planner that fails closed when capacity is unknown or critical.

    Confidence is a heuristic decision score, not a calibrated probability or
    a prediction of model accuracy.
    """

    def __init__(self, hardware: Any, resources: Any):
        self.hardware = hardware
        self.resources = resources

    @staticmethod
    def _resource_level(resources: Any) -> str:
        value = getattr(resources, "nivel_recursos", "desconocido")
        value = getattr(value, "value", value)
        return str(value).strip().lower()

    @staticmethod
    def _validate_inputs(
        tipo_tarea: str,
        tamano_dataset: int,
        precision_objetivo: float,
        permitir_hibrido: bool,
    ) -> tuple[str, int, float]:
        if not isinstance(tipo_tarea, str) or not tipo_tarea.strip():
            raise ValueError("tipo_tarea debe ser un texto no vacío.")
        if isinstance(tamano_dataset, bool) or not isinstance(tamano_dataset, int):
            raise ValueError("tamano_dataset debe ser un entero no negativo.")
        if tamano_dataset < 0:
            raise ValueError("tamano_dataset debe ser un entero no negativo.")
        if isinstance(precision_objetivo, bool) or not isinstance(precision_objetivo, (int, float)):
            raise ValueError("precision_objetivo debe ser numérica.")
        try:
            precision = float(precision_objetivo)
        except OverflowError as error:
            raise ValueError("precision_objetivo debe ser finita y estar entre 0 y 1.") from error
        if not math.isfinite(precision) or not 0.0 <= precision <= 1.0:
            raise ValueError("precision_objetivo debe ser finita y estar entre 0 y 1.")
        if not isinstance(permitir_hibrido, bool):
            raise ValueError("permitir_hibrido debe ser booleano.")
        if permitir_hibrido:
            raise NotImplementedError(
                "La decisión híbrida no está habilitada hasta validar su motor. "
                "Selecciona ML o DL."
            )
        return tipo_tarea.strip(), tamano_dataset, precision

    def decidir(
        self,
        tipo_tarea: str,
        tamano_dataset: int,
        precision_objetivo: float = 0.90,
        permitir_hibrido: bool = False,
    ) -> TrainingDecision:
        task, dataset_size, target_precision = self._validate_inputs(
            tipo_tarea, tamano_dataset, precision_objetivo, permitir_hibrido
        )

        level = self._resource_level(self.resources)
        accepted_levels = {
            "disponible", "available",
            "moderado", "moderate",
            "alto", "high",
        }
        if level not in accepted_levels:
            raise RuntimeError(
                f"Planificación bloqueada: el nivel de recursos es "
                f"desconocido o no reconocido ({level!r})."
            )

        can_ml = getattr(self.resources, "puede_ml", False) is True
        can_dl = (
            getattr(self.resources, "puede_dl", False) is True
            and getattr(self.resources, "gpu_disponible", False) is True
            and getattr(self.hardware, "cuda_disponible", False) is True
        )

        if not can_ml and not can_dl:
            raise RuntimeError(
                "Planificación bloqueada: no hay capacidad ML/DL confirmada "
                "por las métricas disponibles."
            )

        recommendations: list[str] = []
        if level in {"alto", "high"}:
            recommendations.append(
                "La carga del sistema es alta; confirma recursos libres antes de iniciar."
            )

        # Large datasets may benefit from DL, but only when measured GPU capacity
        # is explicitly approved by the resource manager.
        if dataset_size >= 50_000 and can_dl:
            training_type = "dl"
            strategy = "deep_learning"
            framework = "pytorch"
            device = "cuda"
            confidence = 0.90
            reason = (
                f"El dataset tiene {dataset_size} registros y las métricas "
                "confirman capacidad DL y CUDA."
            )
            recommendations.append(
                "Vigila la VRAM durante el entrenamiento; la capacidad observada puede cambiar."
            )
        elif can_ml:
            training_type = "ml"
            strategy = "machine_learning"
            framework = "scikit-learn"
            device = "cpu"
            confidence = 0.88 if dataset_size < 5_000 else 0.82
            reason = (
                f"Se selecciona ML para la tarea {task!r}; la capacidad ML "
                "está confirmada por las métricas disponibles."
            )
            if dataset_size >= 50_000 and not can_dl:
                recommendations.append(
                    "No se confirmó capacidad DL con CUDA; se usa ML como alternativa."
                )
            elif target_precision >= 0.95:
                recommendations.append(
                    "El objetivo de precisión es alto; debe validarse con evaluación independiente."
                )
        elif can_dl:
            training_type = "dl"
            strategy = "deep_learning"
            framework = "pytorch"
            device = "cuda"
            confidence = 0.78
            reason = (
                "La capacidad ML no está confirmada, pero sí hay capacidad DL "
                "y CUDA observadas."
            )
            recommendations.append(
                "Elige una arquitectura y batch size compatibles con la VRAM disponible."
            )
        else:
            # Defensive guard in case the selection policy is extended later.
            raise RuntimeError("No existe una modalidad de entrenamiento autorizada.")

        return TrainingDecision(
            tipo_entrenamiento=training_type,
            estrategia=strategy,
            framework=framework,
            dispositivo=device,
            confianza=confidence,
            motivo=reason,
            recomendaciones=recommendations,
        )
