"""Best-effort hardware telemetry without persistent background polling."""
from __future__ import annotations

from datetime import datetime, timezone
import platform


def collect_hardware_snapshot() -> dict[str, object]:
    """Collect a point-in-time snapshot; unavailable sensors are reported as None."""
    result: dict[str, object] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "cpu_percent": None,
        "ram_total_bytes": None,
        "ram_used_bytes": None,
        "ram_percent": None,
        "gpu": [],
        "notes": [],
    }
    try:
        import psutil
        result["cpu_percent"] = float(psutil.cpu_percent(interval=0.1))
        memory = psutil.virtual_memory()
        result["ram_total_bytes"] = int(memory.total)
        result["ram_used_bytes"] = int(memory.used)
        result["ram_percent"] = float(memory.percent)
    except ImportError:
        result["notes"].append("psutil no está instalado; CPU/RAM no disponibles.")

    try:
        import torch
        if torch.cuda.is_available():
            devices = []
            for index in range(torch.cuda.device_count()):
                free_bytes, total_bytes = torch.cuda.mem_get_info(index)
                devices.append({
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "total_bytes": int(total_bytes),
                    "free_bytes": int(free_bytes),
                    "allocated_bytes": int(torch.cuda.memory_allocated(index)),
                    "reserved_bytes": int(torch.cuda.memory_reserved(index)),
                })
            result["gpu"] = devices
    except (ImportError, RuntimeError, AttributeError) as error:
        result["notes"].append(f"Telemetría CUDA no disponible: {error}")
    return result
