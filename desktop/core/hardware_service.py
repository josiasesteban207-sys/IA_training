"""Read-only lightweight host metrics; does not initialize ML runtimes."""
from __future__ import annotations
from dataclasses import dataclass
import importlib.util
import psutil

@dataclass(frozen=True)
class HardwareSnapshot:
    cpu_percent: float
    memory_percent: float
    memory_used_gb: float
    memory_total_gb: float
    torch_installed: bool

def read_hardware_snapshot() -> HardwareSnapshot:
    memory = psutil.virtual_memory()
    return HardwareSnapshot(
        cpu_percent=psutil.cpu_percent(interval=None),
        memory_percent=memory.percent,
        memory_used_gb=memory.used / 1024**3,
        memory_total_gb=memory.total / 1024**3,
        torch_installed=importlib.util.find_spec("torch") is not None,
    )
