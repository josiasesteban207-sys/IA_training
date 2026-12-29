"""Advisory resource scheduler retained for legacy callers.

This scheduler reports capacity and recommendations only. It never changes
batch sizes, pauses jobs, migrates devices or creates checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from core.resource_monitor import ResourceMonitor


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
            value for value in (
                resource_status.cpu_uso,
                resource_status.ram_uso,
                resource_status.gpu_uso,
            ) if value is not None
        ]
        if any(value >= 95 for value in observed):
            return SchedulerLevel.CRITICO
        if any(value >= 80 for value in observed):
            return SchedulerLevel.ALTO
        if not observed:
            return SchedulerLevel.DESCONOCIDO
        if resource_status.puede_ml or resource_status.puede_dl:
            return SchedulerLevel.MEDIO
        return SchedulerLevel.BAJO

    def calculo(self) -> ResourceStatus:
        resources = self.obtener_recursos()
        cpu = resources["cpu_percent"]
        ram = resources["ram_percent"]
        ram_available = resources["ram_available_gb"]
        gpu_available = bool(resources["gpu_available"])
        gpu_usage = resources["gpu_percent"]
        vram_total = resources["vram_total_gb"]
        vram_used = resources["vram_used_gb"]

        vram_available = (
            max(0.0, float(vram_total) - float(vram_used))
            if vram_total is not None and vram_used is not None else None
        )
        can_ml = cpu is not None and ram is not None and cpu < 90 and ram < 90
        can_dl = (
            gpu_available
            and vram_available is not None
            and vram_available >= 2.0
            and (gpu_usage is None or gpu_usage < 90)
        )
        # The hybrid engine is intentionally blocked until its safety gates exist.
        can_hybrid = False

        recommendations: list[str] = []
        if cpu is None or ram is None:
            recommendations.append("Las métricas de CPU/RAM están incompletas; capacidad ML no confirmada.")
        if cpu is not None and cpu >= 80:
            recommendations.append("Reducir la carga de CPU antes de iniciar otro entrenamiento.")
        if ram is not None and ram >= 80:
            recommendations.append("La memoria RAM disponible puede ser insuficiente.")
        if not gpu_available:
            recommendations.append("No se detectó un runtime CUDA disponible.")
        elif vram_available is None:
            recommendations.append("No se pudo medir la VRAM libre; capacidad DL no confirmada.")
        elif vram_available < 2.0:
            recommendations.append("La VRAM disponible es inferior al mínimo orientativo de 2 GB.")

        status = ResourceStatus(
            cpu_uso=cpu,
            ram_uso=ram,
            ram_disponible_gb=ram_available,
            gpu_disponible=gpu_available,
            gpu_uso=gpu_usage,
            vram_disponible_gb=vram_available,
            puede_ml=can_ml,
            puede_dl=can_dl,
            puede_hibrido=can_hybrid,
            nivel_recursos=SchedulerLevel.BAJO,
            recomendaciones=recommendations,
        )
        status.nivel_recursos = self.decidir_nivel(status)
        return status

    def decidir(self) -> ResourceStatus:
        status = self.calculo()
        if status.nivel_recursos is SchedulerLevel.CRITICO:
            status.recomendaciones.append("Estado crítico: no iniciar nuevas tareas intensivas.")
        elif status.nivel_recursos is SchedulerLevel.DESCONOCIDO:
            status.recomendaciones.append("Nivel de carga desconocido: no hay sensores suficientes.")
        elif status.nivel_recursos is SchedulerLevel.ALTO:
            status.recomendaciones.append("La carga actual es alta.")
        elif status.puede_ml or status.puede_dl:
            status.recomendaciones.append("Hay capacidad observada para al menos una modalidad.")
        else:
            status.recomendaciones.append("No hay capacidad suficiente confirmada para entrenamiento.")
        return status
