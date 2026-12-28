"""Transparent, uncertainty-aware training cost estimates.

Predictions are not guarantees. Time estimates are marked uncalibrated until a
measured pilot or historical throughput is supplied by the caller.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class TrainingRequest:
    samples: int
    epochs: int
    batch_size: int
    dataset_bytes: int = 0
    checkpoint_bytes: int = 0
    checkpoint_count: int = 1
    predicted_peak_vram_bytes: int | None = None
    predicted_peak_ram_bytes: int | None = None
    measured_steps_per_second: float | None = None
    calibration_samples: int = 0
    pilot_seconds: float | None = None
    pilot_steps: int | None = None
    safety_factor: float = 1.25

    def __post_init__(self) -> None:
        for name in ("samples", "epochs", "batch_size", "checkpoint_count"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} debe ser mayor que cero.")
        for name in ("dataset_bytes", "checkpoint_bytes"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} no puede ser negativo.")
        if self.safety_factor < 1.0:
            raise ValueError("safety_factor debe ser igual o mayor que 1.")
        if self.measured_steps_per_second is not None and self.measured_steps_per_second <= 0:
            raise ValueError("measured_steps_per_second debe ser positivo.")
        if self.pilot_seconds is not None and self.pilot_seconds <= 0:
            raise ValueError("pilot_seconds debe ser positivo.")
        if self.pilot_steps is not None and self.pilot_steps <= 0:
            raise ValueError("pilot_steps debe ser positivo.")
        if self.calibration_samples < 0:
            raise ValueError("calibration_samples no puede ser negativo.")


@dataclass(frozen=True)
class TrainingForecast:
    steps_per_epoch: int
    total_steps: int
    estimated_seconds: float | None
    optimistic_seconds: float | None
    conservative_seconds: float | None
    time_calibrated: bool
    estimated_storage_bytes: int
    predicted_peak_vram_bytes: int | None
    predicted_peak_ram_bytes: int | None
    confidence: str
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def estimate_training(request: TrainingRequest) -> TrainingForecast:
    steps_per_epoch = math.ceil(request.samples / request.batch_size)
    total_steps = steps_per_epoch * request.epochs
    throughput = request.measured_steps_per_second
    if throughput is None and request.pilot_seconds and request.pilot_steps:
        throughput = request.pilot_steps / request.pilot_seconds
    calibrated = throughput is not None
    if calibrated:
        base = total_steps / throughput
        expected = base * request.safety_factor
        optimistic = base * max(1.0, request.safety_factor * 0.85)
        conservative = base * request.safety_factor * 1.5
        confidence = "high" if request.calibration_samples >= 10 else (
            "medium" if request.calibration_samples >= 3 or (request.pilot_steps and request.pilot_steps >= 20) else "low"
        )
    else:
        expected = optimistic = conservative = None
        confidence = "low"

    storage = request.dataset_bytes + request.checkpoint_bytes * request.checkpoint_count
    assumptions = [
        "La duración solo se estima si se proporciona una medición piloto o throughput histórico.",
        "El consumo de VRAM/RAM debe medirse en un piloto representativo; no se infiere del tamaño del dataset.",
        f"Se aplica un factor de seguridad de {request.safety_factor:.2f} al tiempo base.",
        "El cálculo de almacenamiento incluye dataset y checkpoints declarados; no incluye cachés ni logs no especificados.",
    ]
    return TrainingForecast(
        steps_per_epoch=steps_per_epoch, total_steps=total_steps,
        estimated_seconds=expected, optimistic_seconds=optimistic,
        conservative_seconds=conservative, time_calibrated=calibrated,
        estimated_storage_bytes=storage,
        predicted_peak_vram_bytes=request.predicted_peak_vram_bytes,
        predicted_peak_ram_bytes=request.predicted_peak_ram_bytes,
        confidence=confidence, assumptions=tuple(assumptions),
    )
