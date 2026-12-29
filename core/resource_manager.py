"""Compatibility resource analysis with explicit unknown sensor values."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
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
    def _percentage(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, Real):
            return None
        try:
            numeric = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        return numeric if math.isfinite(numeric) and 0.0 <= numeric <= 100.0 else None

    @staticmethod
    def _nonnegative(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, Real):
            return None
        try:
            numeric = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        return numeric if math.isfinite(numeric) and numeric >= 0.0 else None

    @staticmethod
    def _cpu_usage() -> float | None:
        try:
            import psutil
            return ResourceManager._percentage(psutil.cpu_percent(interval=0.1))
        except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
            return None

    def _memory_usage(self) -> tuple[float | None, float | None]:
        try:
            import psutil
            memory = psutil.virtual_memory()
            usage = self._percentage(getattr(memory, "percent", None))
            total_bytes = self._nonnegative(getattr(memory, "total", None))
            available_bytes = self._nonnegative(getattr(memory, "available", None))
            if (
                total_bytes is None or total_bytes <= 0.0
                or available_bytes is None or available_bytes > total_bytes
            ):
                available_bytes = None
            available_gb = (
                available_bytes / (1024 ** 3)
                if available_bytes is not None else None
            )
            return usage, available_gb
        except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError, OverflowError):
            # A hardware-profile snapshot may be stale; it is not a substitute
            # for a current available-RAM measurement during capacity planning.
            return None, None

    @staticmethod
    def _gpu_usage() -> tuple[bool, float | None, float | None]:
        try:
            import torch
        except ImportError:
            return False, None, None

        try:
            cuda_available = torch.cuda.is_available()
        except (RuntimeError, OSError, AttributeError, TypeError, ValueError):
            return False, None, None

        if not cuda_available:
            return False, None, None

        # CUDA was positively detected. A later telemetry failure means that
        # VRAM is unknown, not that the CUDA device disappeared.
        try:
            device = torch.cuda.current_device()
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        except (RuntimeError, OSError, AttributeError, TypeError, ValueError, OverflowError):
            return True, None, None

        free_bytes = ResourceManager._nonnegative(free_bytes)
        total_bytes = ResourceManager._nonnegative(total_bytes)
        if (
            free_bytes is None or total_bytes is None
            or total_bytes <= 0.0 or free_bytes > total_bytes
        ):
            return True, None, None
        free_gb = free_bytes / (1024 ** 3)
        if not math.isfinite(free_gb):
            return True, None, None
        return True, None, free_gb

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
        cpu_usage = self._percentage(self._cpu_usage())
        ram_usage, ram_available = self._memory_usage()
        ram_usage = self._percentage(ram_usage)
        ram_available = self._nonnegative(ram_available)
        gpu_available, gpu_usage, vram_available = self._gpu_usage()
        gpu_available = gpu_available is True
        gpu_usage = self._percentage(gpu_usage)
        vram_available = self._nonnegative(vram_available)
        level = self._level(cpu_usage, ram_usage, gpu_usage)

        ram_capacity = self._nonnegative(ram_available)
        has_ram_capacity = ram_capacity is not None and ram_capacity > 0.0
        has_cpu_headroom = cpu_usage is not None and cpu_usage < 90.0
        has_ram_headroom = ram_usage is not None and ram_usage < 90.0
        can_ml = has_cpu_headroom and has_ram_headroom and has_ram_capacity
        free_vram = self._nonnegative(vram_available)
        gpu_load = self._percentage(gpu_usage) if gpu_usage is not None else None
        can_dl = (
            gpu_available and has_cpu_headroom and has_ram_headroom
            and has_ram_capacity
            and free_vram is not None and free_vram >= 2.0
            and (gpu_usage is None or (gpu_load is not None and gpu_load < 90.0))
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
