"""Advisory, resource-bounded architecture recommendations.

Recommendations are starting points, not claims of optimality. They never
instantiate a model, allocate accelerator memory, or start training.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ArchitectureRecommendation:
    family: str
    architecture: str
    hidden_layers: tuple[int, ...]
    output_units: int
    estimated_parameters: int
    confidence: str
    rationale: tuple[str, ...]
    warnings: tuple[str, ...]


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} debe ser un entero positivo.")
    return value


def estimate_dense_parameters(input_units: int, hidden_layers: tuple[int, ...], output_units: int) -> int:
    """Count weights and biases for a fully connected feed-forward network."""
    input_units = _positive_int("input_units", input_units)
    output_units = _positive_int("output_units", output_units)
    previous = input_units
    total = 0
    for index, width in enumerate(hidden_layers):
        width = _positive_int(f"hidden_layers[{index}]", width)
        total += (previous + 1) * width
        previous = width
    total += (previous + 1) * output_units
    return total


def recommend_tabular_mlp(
    *,
    samples: int,
    features: int,
    outputs: int,
    task: str,
    max_parameters: int = 2_000_000,
) -> ArchitectureRecommendation:
    """Recommend a conservative MLP width/depth for a tabular dataset.

    The heuristic uses dataset scale and a hard parameter budget. It is
    intentionally deterministic and framework-independent.
    """
    samples = _positive_int("samples", samples)
    features = _positive_int("features", features)
    outputs = _positive_int("outputs", outputs)
    max_parameters = _positive_int("max_parameters", max_parameters)
    if task not in {"classification", "regression"}:
        raise ValueError("task debe ser classification o regression.")

    warnings: list[str] = []
    rationale = [
        "La anchura inicial se deriva de la raíz cuadrada de features × outputs.",
        "La profundidad se limita según la cantidad de muestras disponibles.",
        "El presupuesto de parámetros limita la arquitectura antes de entrenar.",
    ]
    if samples < max(100, features * 5):
        warnings.append(
            "Hay pocas muestras en relación con las características; compara también "
            "modelos clásicos y usa validación cruzada."
        )

    base_width = max(8, min(256, math.ceil(math.sqrt(features * outputs))))
    sample_ratio = samples / max(features, 1)
    if sample_ratio >= 100 and max_parameters >= 2_000:
        candidate = (base_width, max(8, base_width // 2))
    else:
        candidate = (base_width,)

    # Shrink widths deterministically until the model respects the caller's cap.
    hidden = list(candidate)
    while hidden and estimate_dense_parameters(features, tuple(hidden), outputs) > max_parameters:
        largest = max(range(len(hidden)), key=hidden.__getitem__)
        if hidden[largest] <= 4:
            hidden.pop()
        else:
            hidden[largest] = max(4, hidden[largest] // 2)

    if not hidden:
        # A linear output layer is the safest valid fallback under a tiny budget.
        if features * outputs + outputs > max_parameters:
            raise ValueError(
                "El presupuesto de parámetros es insuficiente incluso para la capa de salida."
            )
        warnings.append("El presupuesto no permite capas ocultas; se recomienda un modelo lineal.")
    parameter_count = estimate_dense_parameters(features, tuple(hidden), outputs)

    confidence = "low" if samples < 100 else "medium"
    if samples >= 1_000 and sample_ratio >= 20:
        confidence = "medium"
    if samples >= 10_000 and sample_ratio >= 100:
        confidence = "medium"

    return ArchitectureRecommendation(
        family="ml",
        architecture="tabular_mlp",
        hidden_layers=tuple(hidden),
        output_units=outputs,
        estimated_parameters=parameter_count,
        confidence=confidence,
        rationale=tuple(rationale),
        warnings=tuple(warnings),
    )
