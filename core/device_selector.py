"""Deterministic, validated selection of authorized training devices."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from core.device_manager import DeviceStatus


@dataclass(frozen=True)
class DeviceScore:
    device_id: str
    puntuacion: float
    motivo: str


class DeviceSelector:
    def __init__(self, device_manager: Any):
        self.device_manager = device_manager

    @staticmethod
    def _validate_request(tipo_entrenamiento: str, memoria_requerida_gb: float) -> None:
        if tipo_entrenamiento not in ("ml", "dl"):
            raise ValueError("tipo_entrenamiento debe ser 'ml' o 'dl'.")
        if isinstance(memoria_requerida_gb, bool) or not isinstance(memoria_requerida_gb, (int, float)):
            raise ValueError("memoria_requerida_gb debe ser numérica.")
        if not math.isfinite(float(memoria_requerida_gb)) or memoria_requerida_gb < 0:
            raise ValueError("memoria_requerida_gb debe ser finita y no negativa.")

    def _evaluate(self, tipo_entrenamiento: str, memoria_requerida_gb: float, requiere_gpu: bool) -> list[DeviceScore]:
        self._validate_request(tipo_entrenamiento, memoria_requerida_gb)
        scores: list[DeviceScore] = []
        for device in self.device_manager.obtener_autorizados():
            if device.estado is DeviceStatus.ENTRENANDO:
                continue
            if requiere_gpu and not device.cuda:
                continue
            if device.ram_gb < memoria_requerida_gb:
                continue

            score = min(float(device.ram_gb), 64.0) / 64.0 * 30.0
            if device.cuda:
                score += 30.0
            score += min(float(device.vram_gb), 24.0) / 24.0 * 25.0
            score += 10.0 if device.ram_gb >= 16 else 5.0
            if tipo_entrenamiento == "dl" and device.cuda:
                score += 5.0
            elif tipo_entrenamiento == "ml" and not device.cuda:
                score += 5.0
            scores.append(DeviceScore(
                device_id=device.id,
                puntuacion=round(score, 2),
                motivo="Puntuación basada en RAM, CUDA, VRAM y modalidad solicitada.",
            ))
        return sorted(scores, key=lambda item: (-item.puntuacion, item.device_id))

    def seleccionar(self, tipo_entrenamiento="ml", memoria_requerida_gb=0.0, requiere_gpu=False) -> DeviceScore:
        candidates = self._evaluate(tipo_entrenamiento, memoria_requerida_gb, requiere_gpu)
        if not candidates:
            raise RuntimeError("No existe ningún dispositivo autorizado y disponible para este entrenamiento.")
        return candidates[0]

    def evaluar_dispositivos(self, tipo_entrenamiento="ml", memoria_requerida_gb=0.0, requiere_gpu=False) -> list[DeviceScore]:
        return self._evaluate(tipo_entrenamiento, memoria_requerida_gb, requiere_gpu)
