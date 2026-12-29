"""Conservative compatibility scheduler for the legacy resource monitor."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from core.resource_monitor import ResourceLevel, ResourceMonitor


class SchedulerLevel(Enum):
    BAJO = "bajo"
    MEDIO = "medio"
    ALTO = "alto"
    CRITICO = "critico"
    DESCONOCIDO = "desconocido"


class SchedulerAction(Enum):
    CONTINUAR = "continuar"
    PAUSAR = "pausar"
    REANUDAR = "reanudar"
    REDUCIR_BATCH = "reducir_batch"
    CAMBIAR_CPU = "cambiar_cpu"
    CAMBIAR_GPU = "cambiar_gpu"
    MIGRAR_DISPOSITIVO = "migrar_dispositivo"
    CREAR_CHECKPOINT = "crear_checkpoint"
    DETENER = "detener"


@dataclass
class SchedulerDecision:
    accion: SchedulerAction
    nivel: SchedulerLevel
    motivo: str
    recomendaciones: list[str] = field(default_factory=list)
    prioridad: int = 0


@dataclass
class ResourceStatus:
    cpu_uso: float | None
    ram_uso: float | None
    ram_disponible_gb: float | None
    gpu_disponible: bool
    gpu_uso: float | None
    vram_disponible_gb: float | None
    puede_ml: bool
    puede_dl: bool
    puede_hibrido: bool
    nivel_recursos: SchedulerLevel
    recomendaciones: list[str] = field(default_factory=list)


class ResourceScheduler:
    """Advisory-only scheduler. It never launches or migrates training jobs."""

    def __init__(self, hardware_profile: Any):
        self.resource_monitor = ResourceMonitor(hardware_profile)

    def obtener_recursos(self) -> dict[str, Any]:
        cpu = self.resource_monitor.obtener_cpu()
        ram, ram_available = self.resource_monitor.obtener_ram()
        gpu, gpu_usage, vram_used, vram_total = self.resource_monitor.obtener_gpu()
        return {
            "cpu_percent": cpu,
            "ram_percent": ram,
            "ram_available_gb": ram_available,
            "gpu_available": gpu,
            "gpu_percent": gpu_usage,
            "vram_used_gb": vram_used,
            "vram_total_gb": vram_total,
        }

    @staticmethod
    def decidir_nivel(resource_status: ResourceStatus) -> SchedulerLevel:
        observed = [
            value for value in (resource_status.cpu_uso, resource_status.ram_uso)
            if value is not None
        ]
        if not observed:
            return SchedulerLevel.DESCONOCIDO
        if any(value >= 95 for value in observed):
            return SchedulerLevel.CRITICO
        if any(value >= 80 for value in observed):
            return SchedulerLevel.ALTO
        if any(value >= 55 for value in observed):
            return SchedulerLevel.MEDIO
        return SchedulerLevel.BAJO

    def calculo(self) -> ResourceStatus:
        resources = self.obtener_recursos()
        cpu = resources["cpu_percent"]
        ram = resources["ram_percent"]
        ram_available = resources["ram_available_gb"]
        gpu = resources["gpu_available"]
        vram_total = resources["vram_total_gb"]
        vram_used = resources["vram_used_gb"]
        free_vram = (
            max(0.0, vram_total - vram_used)
            if vram_total is not None and vram_used is not None
            else None
        )

        ml_ok = cpu is not None and ram is not None and cpu < 90 and ram < 90
        dl_ok = bool(gpu and free_vram is not None and free_vram >= 2.0)
        # Hybrid engine remains intentionally blocked pending validation.
        hybrid_ok = False

        provisional = ResourceStatus(
            cpu_uso=cpu,
            ram_uso=ram,
            ram_disponible_gb=ram_available,
            gpu_disponible=gpu,
            gpu_uso=resources["gpu_percent"],
            vram_disponible_gb=free_vram,
            puede_ml=ml_ok,
            puede_dl=dl_ok,
            puede_hibrido=hybrid_ok,
            nivel_recursos=SchedulerLevel.DESCONOCIDO,
        )
        provisional.nivel_recursos = self.decidir_nivel(provisional)

        recommendations: list[str] = []
        if cpu is None or ram is None:
            recommendations.append("CPU/RAM no medidos: no se confirma capacidad ML.")
        if provisional.nivel_recursos == SchedulerLevel.CRITICO:
            recommendations.append("Presión crítica de recursos; evita iniciar nuevas cargas.")
        elif provisional.nivel_recursos == SchedulerLevel.ALTO:
            recommendations.append("Carga elevada; considera reducir el tamaño del trabajo.")
        if not gpu:
            recommendations.append("No hay CUDA disponible para entrenamiento DL en GPU.")
        elif free_vram is None:
            recommendations.append("VRAM libre desconocida; capacidad DL no confirmada.")
        elif free_vram < 2.0:
            recommendations.append("VRAM libre inferior al mínimo orientativo de 2 GB.")
        provisional.recomendaciones = recommendations
        return provisional

    def decidir(self) -> ResourceStatus:
        # Compatibility API: returns an assessment, not an execution command.
        return self.calculo()
