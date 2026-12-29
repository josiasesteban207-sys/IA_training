"""Validation-first planner for proposed dataset preparation actions."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


@dataclass
class PreparationAction:
    nombre: str
    descripcion: str
    prioridad: str
    automatizable: bool


@dataclass
class PreparationPlan:
    acciones: list[PreparationAction] = field(default_factory=list)
    estado: str = "pendiente"


class DatasetPreparationEngine:
    """Produces recommendations only; it never mutates source datasets."""

    @staticmethod
    def _count(profile: Any, field_name: str) -> int:
        value = getattr(profile, field_name, None)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"profile.{field_name} debe ser un entero no negativo.")
        return value

    def crear_plan(self, profile: Any) -> PreparationPlan:
        if profile is None:
            raise ValueError("Se requiere un perfil de dataset.")
        duplicates = self._count(profile, "duplicados")
        corrupted = self._count(profile, "archivos_corruptos")
        classes = getattr(profile, "clases", None)
        if not isinstance(classes, dict):
            raise ValueError("profile.clases debe ser un diccionario.")
        counts: list[int] = []
        for label, count in classes.items():
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Las etiquetas de clase deben ser textos no vacíos.")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("Las cantidades por clase deben ser enteros no negativos.")
            counts.append(count)

        dataset_type = getattr(profile, "tipo", None)
        if not isinstance(dataset_type, str) or not dataset_type.strip():
            raise ValueError("profile.tipo debe ser un texto no vacío.")

        plan = PreparationPlan()
        if duplicates:
            plan.acciones.append(PreparationAction(
                "revisar_duplicados",
                "Revisar archivos duplicados antes de decidir cuáles conservar.",
                "alta",
                False,
            ))
        if corrupted:
            plan.acciones.append(PreparationAction(
                "aislar_corruptos",
                "Aislar archivos que no superaron la validación.",
                "alta",
                False,
            ))
        if len(counts) >= 2 and min(counts) > 0 and max(counts) / min(counts) > 3:
            plan.acciones.append(PreparationAction(
                "revisar_desbalance",
                "Existe un desbalance significativo entre clases; evaluar una estrategia sin alterar la partición de test.",
                "media",
                False,
            ))
        if dataset_type in ("image", "tabular", "json"):
            plan.acciones.append(PreparationAction(
                "dividir_dataset",
                "Definir particiones train, validation y test evitando fuga de datos.",
                "alta",
                False,
            ))
        if dataset_type == "image":
            plan.acciones.append(PreparationAction(
                "normalizar_imagenes",
                "Definir una transformación reproducible de imágenes para el modelo.",
                "media",
                False,
            ))

        plan.estado = "pendiente_aprobacion" if plan.acciones else "sin_acciones"
        return plan
