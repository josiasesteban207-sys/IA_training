"""Runtime resource sampling for supervised local experiments.

The monitor records process/system CPU and RAM plus destination-volume space.
CUDA peak memory is read from PyTorch when available. Missing sensors remain
None; the monitor never changes process or device resource limits.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import threading
import time
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ResourceSnapshot:
    recorded_at: float
    process_cpu_percent: float | None
    system_cpu_percent: float | None
    process_rss_bytes: int | None
    system_ram_available_bytes: int | None
    system_ram_total_bytes: int | None
    storage_free_bytes: int | None
    cuda_allocated_bytes: int | None
    cuda_reserved_bytes: int | None
    cuda_peak_allocated_bytes: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResourceMonitor:
    """Sample resource usage periodically until stop() is called."""

    def __init__(self, storage_path: str | Path | None = None, interval_seconds: float = 1.0):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds debe ser positivo.")
        self.storage_path = Path(storage_path).expanduser() if storage_path else None
        self.interval_seconds = float(interval_seconds)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._snapshots: list[ResourceSnapshot] = []
        self._process = None

    def _capture(self) -> ResourceSnapshot:
        try:
            import psutil
            if self._process is None:
                self._process = psutil.Process()
            process_cpu = float(self._process.cpu_percent(interval=None))
            rss = int(self._process.memory_info().rss)
            system_cpu = float(psutil.cpu_percent(interval=None))
            memory = psutil.virtual_memory()
            ram_available, ram_total = int(memory.available), int(memory.total)
        except Exception:
            process_cpu = rss = system_cpu = ram_available = ram_total = None

        storage_free = None
        if self.storage_path is not None:
            try:
                import shutil
                target = self.storage_path
                while not target.exists() and target != target.parent:
                    target = target.parent
                if target.exists():
                    storage_free = int(shutil.disk_usage(target).free)
            except OSError:
                pass

        allocated = reserved = peak = None
        try:
            import torch
            if torch.cuda.is_available():
                device = torch.cuda.current_device()
                allocated = int(torch.cuda.memory_allocated(device))
                reserved = int(torch.cuda.memory_reserved(device))
                peak = int(torch.cuda.max_memory_allocated(device))
        except (ImportError, RuntimeError, OSError):
            pass

        return ResourceSnapshot(
            recorded_at=time.time(),
            process_cpu_percent=process_cpu,
            system_cpu_percent=system_cpu,
            process_rss_bytes=rss,
            system_ram_available_bytes=ram_available,
            system_ram_total_bytes=ram_total,
            storage_free_bytes=storage_free,
            cuda_allocated_bytes=allocated,
            cuda_reserved_bytes=reserved,
            cuda_peak_allocated_bytes=peak,
        )

    def snapshots(self) -> tuple[ResourceSnapshot, ...]:
        """Return an immutable copy of samples collected so far."""
        with self._lock:
            return tuple(self._snapshots)

    def sample_now(self) -> ResourceSnapshot:
        snapshot = self._capture()
        with self._lock:
            self._snapshots.append(snapshot)
        return snapshot

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("El monitor ya está activo.")
        self._stop.clear()
        with self._lock:
            self._snapshots.clear()
        self.sample_now()
        self._thread = threading.Thread(target=self._run, name="ai-trainer-resource-monitor", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self.sample_now()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_seconds * 2))
            if self._thread.is_alive():
                raise RuntimeError("El monitor no pudo detenerse dentro del tiempo esperado.")
        self.sample_now()
        with self._lock:
            samples = list(self._snapshots)
        def maximum(field: str):
            values = [getattr(item, field) for item in samples]
            values = [value for value in values if value is not None]
            return max(values) if values else None
        def minimum(field: str):
            values = [getattr(item, field) for item in samples]
            values = [value for value in values if value is not None]
            return min(values) if values else None
        return {
            "sample_count": len(samples),
            "sampling_interval_seconds": self.interval_seconds,
            "process_cpu_peak_percent": maximum("process_cpu_percent"),
            "system_cpu_peak_percent": maximum("system_cpu_percent"),
            "process_rss_peak_bytes": maximum("process_rss_bytes"),
            "system_ram_available_min_bytes": minimum("system_ram_available_bytes"),
            "system_ram_total_bytes": maximum("system_ram_total_bytes"),
            "storage_free_start_bytes": samples[0].storage_free_bytes if samples else None,
            "storage_free_end_bytes": samples[-1].storage_free_bytes if samples else None,
            "cuda_allocated_end_bytes": samples[-1].cuda_allocated_bytes if samples else None,
            "cuda_reserved_end_bytes": samples[-1].cuda_reserved_bytes if samples else None,
            "cuda_peak_allocated_bytes": maximum("cuda_peak_allocated_bytes"),
        }
