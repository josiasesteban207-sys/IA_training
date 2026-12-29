"""Legacy resource monitor retained as a compatibility adapter.

The modern training engine uses core.telemetry.resources. This module remains
available for old callers, but reports unavailable measurements as None.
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
    """Compatibility monitor. Prefer core.telemetry.resources for new code."""

    def __init__(self, hardware_profile: Any):
        self.hardware = hardware_profile
        self.snapshots: list[ResourceSnapshot] = []

    def obtener_cpu(self) -> float | None:
        try:
            import psutil
            return float(psutil.cpu_percent(interval=0.1))
        except (ImportError, OSError, RuntimeError):
            return None

    def obtener_ram(self) -> tuple[float | None, float | None]:
        try:
            import psutil
            memory = psutil.virtual_memory()
            return float(memory.percent), float(memory.available / (1024 ** 3))
        except (ImportError, OSError, RuntimeError):
            available = getattr(self.hardware, "ram_disponible_gb", None)
            return None, float(available) if isinstance(available, (int, float)) else None

    def obtener_gpu(self) -> tuple[bool, float | None, float | None, float | None]:
        gpu_available = bool(
            getattr(self.hardware, "cuda_disponible",
                    getattr(self.hardware, "gpu_disponible", False))
        )
        if not gpu_available:
            return False, None, None, None
        try:
            import torch
            if not torch.cuda.is_available():
                return False, None, None, None
            device = torch.cuda.current_device()
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            allocated_bytes = torch.cuda.memory_allocated(device)
            return (
                True,
                None,
                float(allocated_bytes / (1024 ** 3)),
                float(total_bytes / (1024 ** 3)),
            )
        except (ImportError, RuntimeError, OSError, AttributeError):
            return False, None, None, None

    def obtener_bateria(self) -> tuple[float | None, bool | None]:
        return (
            getattr(self.hardware, "bateria_porcentaje", None),
            getattr(self.hardware, "conectado_corriente", None),
        )

    def obtener_disco(self) -> float | None:
        try:
            import psutil
            disk = psutil.disk_usage(os.path.abspath(os.sep))
            return float(disk.free / (1024 ** 3))
        except (ImportError, OSError, RuntimeError):
            return None

    @staticmethod
    def evaluar_estado_general(
        cpu_percent: float | None,
        ram_percent: float | None,
        gpu_percent: float | None,
    ) -> ResourceLevel:
        observed = [
            value for value in (cpu_percent, ram_percent, gpu_percent)
            if value is not None
        ]
        if not observed:
            return ResourceLevel.UNKNOWN
        if any(value >= 95 for value in observed):
            return ResourceLevel.CRITICAL
        if any(value >= 80 for value in observed):
            return ResourceLevel.HIGH
        if any(value >= 55 for value in observed):
            return ResourceLevel.MODERATE
        return ResourceLevel.LOW

    @staticmethod
    def generar_recomendaciones(snapshot: ResourceSnapshot) -> list[str]:
        recommendations: list[str] = []
        labels = {
            ResourceLevel.CRITICAL: "El sistema está en estado crítico.",
            ResourceLevel.HIGH: "El sistema está bajo alta carga.",
            ResourceLevel.MODERATE: "El sistema tiene una carga moderada.",
            ResourceLevel.LOW: "No se observa carga elevada en las métricas disponibles.",
            ResourceLevel.UNKNOWN: "No hay métricas suficientes para determinar la carga.",
        }
        recommendations.append(labels[snapshot.estado_general])
        if snapshot.cpu_percent is None or snapshot.ram_percent is None:
            recommendations.append("CPU o RAM no pudieron medirse; capacidad no confirmada.")
        if snapshot.cpu_percent is not None and snapshot.cpu_percent >= 90:
            recommendations.append("Uso de CPU muy alto.")
        if snapshot.ram_percent is not None and snapshot.ram_percent >= 90:
            recommendations.append("La memoria RAM está casi llena.")
        if not snapshot.gpu_available:
            recommendations.append("No hay un runtime CUDA disponible.")
        elif snapshot.vram_total_gb is None:
            recommendations.append("No se pudo medir la memoria de la GPU.")
        if (
            snapshot.battery_percent is not None
            and snapshot.charging is False
            and snapshot.battery_percent < 20
        ):
            recommendations.append("La batería es baja; conecta el equipo.")
        if snapshot.disk_free_gb is not None and snapshot.disk_free_gb < 10:
            recommendations.append("Queda poco espacio libre en el disco.")
        return recommendations

    def Capturar(self) -> ResourceSnapshot:
        cpu_percent = self.obtener_cpu()
        ram_percent, ram_available_gb = self.obtener_ram()
        gpu_available, gpu_percent, vram_used_gb, vram_total_gb = self.obtener_gpu()
        battery_percent, charging = self.obtener_bateria()
        disk_free_gb = self.obtener_disco()
        estado_general = self.evaluar_estado_general(
            cpu_percent, ram_percent, gpu_percent
        )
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
            estado_general=estado_general,
        )
        snapshot.recomendaciones = self.generar_recomendaciones(snapshot)
        self.snapshots.append(snapshot)
        return snapshot

    def ultimo_snapshot(self) -> ResourceSnapshot | None:
        return self.snapshots[-1] if self.snapshots else None

    def historial_snapshots(self) -> list[ResourceSnapshot]:
        return list(self.snapshots)

    def limpiar_historial(self) -> None:
        self.snapshots.clear()

    @staticmethod
    def imprimir_estado(snapshot: ResourceSnapshot) -> None:
        def show(value: float | None, suffix: str = "") -> str:
            return "N/A" if value is None else f"{value:.1f}{suffix}"

        print("=========== RESOURCE MONITOR (LEGACY) ===========")
        print(f"CPU.............{show(snapshot.cpu_percent, '%')}")
        print(f"RAM.............{show(snapshot.ram_percent, '%')}")
        print(f"RAM disponible..{show(snapshot.ram_available_gb)} GB")
        print(f"GPU.............{'disponible' if snapshot.gpu_available else 'N/A'}")
        print(f"VRAM usada......{show(snapshot.vram_used_gb)} GB")
        print(f"VRAM total......{show(snapshot.vram_total_gb)} GB")
        print(f"Batería.........{show(snapshot.battery_percent, '%')}")
        print(f"Disco libre.....{show(snapshot.disk_free_gb)} GB")
        print(f"Estado..........{snapshot.estado_general.value}")
        for recommendation in snapshot.recomendaciones:
            print(f"- {recommendation}")
