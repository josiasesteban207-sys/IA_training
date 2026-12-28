"""Read-only live resource sampling facade."""
from __future__ import annotations

from typing import Any

from core.telemetry.resources import ResourceMonitor, ResourceSnapshot


class LiveResourceSession:
    """Manage a monitor and expose snapshots while it is running."""

    def __init__(self, storage_path=None, interval_seconds: float = 1.0):
        self.monitor = ResourceMonitor(storage_path=storage_path, interval_seconds=interval_seconds)
        self._started = False

    def start(self) -> None:
        self.monitor.start()
        self._started = True

    def latest(self) -> ResourceSnapshot | None:
        snapshots = self.monitor.snapshots()
        return snapshots[-1] if snapshots else None

    def history(self) -> tuple[ResourceSnapshot, ...]:
        return tuple(self.monitor.snapshots())

    def stop(self) -> dict[str, Any]:
        if not self._started:
            raise RuntimeError("La sesión de monitor no ha comenzado.")
        summary = self.monitor.stop()
        self._started = False
        return summary
