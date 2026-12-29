"""Compatibility resource monitor for the original AI_TRAINER API.

The modern training engine uses core.telemetry.resources. This module remains
for legacy callers and exposes its historical Spanish API without pretending
that unavailable sensors returned zero usage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import os
import time
from typing import Any


class ResourceLevel(Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


@dataclass
class ResourceSnapshot:
    cpu_percent: float | None
    ram_percent: float | None
    ram_available_gb: float | None
    gpu_available: bool
    gpu_percent: float | None
    vram_used_gb: float | None
    vram_total_gb: float | None
    battery_percent: float | None
    charging: bool | None
    disk_free_gb: float | None
    estado_general: ResourceLevel
    recomendaciones: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


class ResourceMonitor:
    """Collect one-shot system observations for legacy components."""

    def __init__(self, hardware_profile: Any):
        self.hardware = hardware_profile
        self.snapshots: list[ResourceSnapshot] = []

    @staticmethod
    def _psutil():
        try:
            import psutil
            return psutil
        except ImportError:
            return None

    def obtener_cpu(self) -> float | None:
        psutil = self._psutil()
        if psutil is None:
            return None
        try:
            return float(psutil.cpu_percent(interval=None))
        except (OSError, RuntimeError):
            return None

    def obtener_ram(self) -> tuple[float | None, float | None]:
        psutil = self._psutil()
        if psutil is None:
            return None, None
        try:
            memory = psutil.virtual_memory()
            return float(memory.percent), float(memory.available / (1024 ** 3))
        except (OSError, RuntimeError, AttributeError):
            return None, None

    def obtener_gpu(self) -> tuple[bool, float | None, float | None, float | None]:
        try:
            import torch
            if not torch.cuda.is_available():
                return False, None, None, None
            device = torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(device)
            used = float(torch.cuda.memory_allocated(device) / (1024 ** 3))
            total = float(properties.total_memory / (1024 ** 3))
            # PyTorch does not expose total device utilization reliably.
            return True, None, used, total
        except (ImportError, RuntimeError, OSError, AttributeError):
            return False, None, None, None

    def obtener_bateria(self) -> tuple[float | None, bool | None]:
        psutil = self._psutil()
        if psutil is not None:
            try:
                battery = psutil.sensors_battery()
                if battery is not None:
                    return float(battery.percent), bool(battery.power_plugged)
            except (OSError, RuntimeError, AttributeError):
                pass
        percent = getattr(self.hardware, "bateria_porcentaje", None)
        charging = getattr(self.hardware, "conectado_corriente", None)
        return (
            float(percent) if isinstance(percent, (int, float)) else None,
            bool(charging) if charging is not None else None,
        )

    def obtener_disco(self) -> float | None:
        psutil = self._psutil()
        if psutil is None:
            return None
        try:
            return float(psutil.disk_usage(os.path.abspath(os.sep)).free / (1024 ** 3))
        except (OSError, RuntimeError, AttributeError):
            return None

    @staticmethod
    def evaluar_estado_general(
        cpu_percent: float | None,
        ram_percent: float | None,
        gpu_percent: float | None,
    ) -> ResourceLevel:
        values = [value for value in (cpu_percent, ram_percent, gpu_percent) if value is not None]
        if not values:
            return ResourceLevel.UNKNOWN
        if any(value >= 95 for value in values):
            return ResourceLevel.CRITICAL
        if any(value >= 80 for value in values):
            return ResourceLevel.HIGH
        if any(value >= 55 for value in values):
            return ResourceLevel.MODERATE
        return ResourceLevel.LOW

    @staticmethod
    def generar_recomendaciones(snapshot: ResourceSnapshot) -> list[str]:
        recommendations: list[str] = []
        if snapshot.estado_general is ResourceLevel.CRITICAL:
            recommendations.append("La carga de recursos es crítica; evita iniciar nuevas tareas intensivas.")
        elif snapshot.estado_general is ResourceLevel.HIGH:
            recommendations.append("La carga de recursos es alta.")
        elif snapshot.estado_general is ResourceLevel.MODERATE:
            recommendations.append("La carga de recursos es moderada.")
        elif snapshot.estado_general is ResourceLevel.UNKNOWN:
            recommendations.append("No hay métricas suficientes para determinar el nivel de carga.")
        else:
            recommendations.append("No se detecta una carga elevada en las métricas disponibles.")

        if snapshot.cpu_percent is not None and snapshot.cpu_percent >= 90:
            recommendations.append("El uso de CPU es muy alto.")
        if snapshot.ram_percent is not None and snapshot.ram_percent >= 90:
            recommendations.append("La memoria RAM disponible es limitada.")
        if not snapshot.gpu_available:
            recommendations.append("No hay un runtime CUDA disponible; el entrenamiento DL no debe asumir GPU.")
        if (
            snapshot.battery_percent is not None
            and snapshot.charging is False
            and snapshot.battery_percent < 20
        ):
            recommendations.append("La batería está baja.")
        if snapshot.disk_free_gb is not None and snapshot.disk_free_gb < 10:
            recommendations.append("Queda poco espacio libre en disco.")
        return recommendations

    def Capturar(self) -> ResourceSnapshot:
        cpu_percent = self.obtener_cpu()
        ram_percent, ram_available_gb = self.obtener_ram()
        gpu_available, gpu_percent, vram_used_gb, vram_total_gb = self.obtener_gpu()
        battery_percent, charging = self.obtener_bateria()
        disk_free_gb = self.obtener_disco()
        state = self.evaluar_estado_general(cpu_percent, ram_percent, gpu_percent)

        # Construct the snapshot before deriving recommendations from it.
        snapshot = ResourceSnapshot(
            cpu_percent=cpu_percent,
            ram_percent=ram_percent,
            ram_available_gb=ram_available_gb,
            gpu_available=gpu_available,
            gpu_percent=gpu_percent,
            vram_used_gb=vram_used_gb,
            vram_total_gb=vram_total_gb,
            battery_percent=battery_percent,
            charging=charging,
            disk_free_gb=disk_free_gb,
            estado_general=state,
        )
        snapshot.recomendaciones = self.generar_recomendaciones(snapshot)
        self.snapshots.append(snapshot)
        return snapshot

    capturar = Capturar

    def ultimo_snapshot(self) -> ResourceSnapshot | None:
        return self.snapshots[-1] if self.snapshots else None

    def historial_snapshots(self) -> list[ResourceSnapshot]:
        return list(self.snapshots)

    def limpiar_historial(self) -> None:
        self.snapshots.clear()

    @staticmethod
    def imprimir_estado(snapshot: ResourceSnapshot) -> None:
        print("=========== RECURSO MONITOR =============")
        fields = (
            ("CPU", snapshot.cpu_percent, "%"),
            ("RAM", snapshot.ram_percent, "%"),
            ("RAM disponible", snapshot.ram_available_gb, " GB"),
            ("GPU", snapshot.gpu_percent, "%"),
            ("VRAM usada", snapshot.vram_used_gb, " GB"),
            ("VRAM total", snapshot.vram_total_gb, " GB"),
            ("Batería", snapshot.battery_percent, "%"),
            ("Disco libre", snapshot.disk_free_gb, " GB"),
        )
        for label, value, suffix in fields:
            rendered = "N/D" if value is None else f"{value:.2f}{suffix}"
            print(f"{label}: {rendered}")
        print(f"Estado general: {snapshot.estado_general.value}")
        for recommendation in snapshot.recomendaciones:
            print(f"- {recommendation}")
