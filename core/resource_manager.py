"""Compatibility resource analysis with explicit unknown sensor values."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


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
    nivel_recursos: str
    recomendaciones: list[str]


class ResourceManager:
    """Read-only compatibility facade for legacy resource planning."""

    def __init__(self, hardware_profile: Any):
        self.hardware = hardware_profile

    @staticmethod
    def _cpu_usage() -> float | None:
        try:
            import psutil
            return float(psutil.cpu_percent(interval=0.1))
        except (ImportError, OSError, RuntimeError):
            return None

    def _memory_usage(self) -> tuple[float | None, float | None]:
        try:
            import psutil
            memory = psutil.virtual_memory()
            return float(memory.percent), float(memory.available / (1024 ** 3))
        except (ImportError, OSError, RuntimeError, AttributeError):
            available = getattr(self.hardware, "ram_disponible_gb", None)
            return None, float(available) if isinstance(available, (int, float)) else None

    @staticmethod
    def _gpu_usage() -> tuple[bool, float | None, float | None]:
        try:
            import torch
            if not torch.cuda.is_available():
                return False, None, None
            device = torch.cuda.current_device()
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            return True, None, float(free_bytes / (1024 ** 3))
        except (ImportError, RuntimeError, OSError, AttributeError):
            return False, None, None

    @staticmethod
    def _level(cpu: float | None, ram: float | None, gpu: float | None) -> str:
        observed: list[float] = []
        for value in (cpu, ram, gpu):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            try:
                numeric = float(value)
            except OverflowError:
                continue
            if math.isfinite(numeric) and 0.0 <= numeric <= 100.0:
                observed.append(numeric)

        if not observed:
            return "desconocido"
        if any(value >= 95 for value in observed):
            return "critico"
        if any(value >= 80 for value in observed):
            return "alto"
        if any(value >= 55 for value in observed):
            return "moderado"
        return "disponible"

    def analizar(self) -> ResourceStatus:
        cpu_usage = self._cpu_usage()
        ram_usage, ram_available = self._memory_usage()
        gpu_available, gpu_usage, vram_available = self._gpu_usage()
        level = self._level(cpu_usage, ram_usage, gpu_usage)

        can_ml = (
            cpu_usage is not None and ram_usage is not None
            and cpu_usage < 90 and ram_usage < 90
        )
        can_dl = (
            gpu_available and vram_available is not None
            and vram_available >= 2.0
            and (gpu_usage is None or gpu_usage < 90)
        )
        # Hybrid training remains intentionally unavailable.
        can_hybrid = False

        recommendations: list[str] = []
        if cpu_usage is None or ram_usage is None:
            recommendations.append(
                "Las métricas de CPU/RAM están incompletas; capacidad ML no confirmada."
            )
        if level == "critico":
            recommendations.append(
                "Los recursos están en nivel crítico; no inicies nuevas tareas intensivas."
            )
        elif level == "alto":
            recommendations.append("La utilización del sistema es alta.")
        elif level == "moderado":
            recommendations.append("La carga del sistema es moderada.")
        elif level == "desconocido":
            recommendations.append(
                "No se pudo determinar el nivel de recursos porque no hay métricas válidas."
            )
        else:
            recommendations.append(
                "No se observa carga elevada en las métricas disponibles."
            )
        if not gpu_available:
            recommendations.append("No se detectó un runtime CUDA disponible.")
        elif vram_available is None:
            recommendations.append("No se pudo medir la VRAM disponible.")
        elif vram_available < 2.0:
            recommendations.append("La VRAM disponible es inferior al mínimo orientativo de 2 GB.")

        return ResourceStatus(
            cpu_uso=cpu_usage,
            ram_uso=ram_usage,
            ram_disponible_gb=ram_available,
            gpu_disponible=gpu_available,
            gpu_uso=gpu_usage,
            vram_disponible_gb=vram_available,
            puede_ml=can_ml,
            puede_dl=can_dl,
            puede_hibrido=can_hybrid,
            nivel_recursos=level,
            recomendaciones=recommendations,
        )
