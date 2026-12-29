from types import SimpleNamespace, ModuleType
import sys

import pytest

from core.resource_monitor import ResourceLevel, ResourceMonitor, ResourceSnapshot
from core.resourcescheduler import ResourceScheduler, ResourceStatus, SchedulerLevel


class FakeMonitor:
    def __init__(self, values):
        self.values = values
    def obtener_cpu(self):
        return self.values["cpu_percent"]
    def obtener_ram(self):
        return self.values["ram_percent"], self.values["ram_available_gb"]
    def obtener_gpu(self):
        return (
            self.values["gpu_available"],
            self.values["gpu_percent"],
            self.values["vram_used_gb"],
            self.values["vram_total_gb"],
        )


def test_legacy_resource_monitor_builds_snapshot_before_recommendations(monkeypatch):
    monitor = ResourceMonitor(SimpleNamespace())
    monkeypatch.setattr(monitor, "obtener_cpu", lambda: 96.0)
    monkeypatch.setattr(monitor, "obtener_ram", lambda: (91.0, 0.5))
    monkeypatch.setattr(monitor, "obtener_gpu", lambda: (False, None, None, None))
    monkeypatch.setattr(monitor, "obtener_bateria", lambda: (10.0, False))
    monkeypatch.setattr(monitor, "obtener_disco", lambda: 5.0)

    snapshot = monitor.Capturar()

    assert snapshot.estado_general is ResourceLevel.CRITICAL
    assert snapshot in monitor.historial_snapshots()
    assert any("crítica" in item for item in snapshot.recomendaciones)
    assert monitor.ultimo_snapshot() is snapshot


def test_resource_monitor_handles_unavailable_sensors_without_fake_zeroes(monkeypatch):
    monitor = ResourceMonitor(SimpleNamespace())
    monkeypatch.setattr(monitor, "obtener_cpu", lambda: None)
    monkeypatch.setattr(monitor, "obtener_ram", lambda: (None, None))
    monkeypatch.setattr(monitor, "obtener_gpu", lambda: (False, None, None, None))
    monkeypatch.setattr(monitor, "obtener_bateria", lambda: (None, None))
    monkeypatch.setattr(monitor, "obtener_disco", lambda: None)

    snapshot = monitor.capturar()

    assert snapshot.cpu_percent is None
    assert snapshot.ram_percent is None
    assert snapshot.disk_free_gb is None
    assert snapshot.estado_general is ResourceLevel.UNKNOWN


def test_scheduler_preserves_critical_level_and_uses_measured_vram():
    scheduler = ResourceScheduler(SimpleNamespace())
    scheduler.resource_monitor = FakeMonitor({
        "cpu_percent": 96.0,
        "ram_percent": 40.0,
        "ram_available_gb": 8.0,
        "gpu_available": True,
        "gpu_percent": None,
        "vram_used_gb": 1.0,
        "vram_total_gb": 4.0,
    })

    status = scheduler.decidir()

    assert status.nivel_recursos is SchedulerLevel.CRITICO
    assert status.vram_disponible_gb == 3.0
    assert not status.puede_hibrido


def test_scheduler_does_not_claim_training_capacity_when_metrics_are_unknown():
    scheduler = ResourceScheduler(SimpleNamespace())
    scheduler.resource_monitor = FakeMonitor({
        "cpu_percent": None,
        "ram_percent": None,
        "ram_available_gb": None,
        "gpu_available": False,
        "gpu_percent": None,
        "vram_used_gb": None,
        "vram_total_gb": None,
    })

    status = scheduler.calculo()

    assert not status.puede_ml
    assert not status.puede_dl
    assert status.vram_disponible_gb is None
    assert status.nivel_recursos is SchedulerLevel.DESCONOCIDO


def test_decidir_nivel_critical_threshold_is_not_overwritten():
    status = ResourceStatus(
        cpu_uso=95.0,
        ram_uso=20.0,
        ram_disponible_gb=10.0,
        gpu_disponible=False,
        gpu_uso=None,
        vram_disponible_gb=0.0,
        puede_ml=False,
        puede_dl=False,
        puede_hibrido=False,
        nivel_recursos=SchedulerLevel.BAJO,
    )

    assert ResourceScheduler.decidir_nivel(status) is SchedulerLevel.CRITICO


def test_monitor_distinguishes_unknown_from_low_pressure():
    assert ResourceMonitor.evaluar_estado_general(None, None, None) is ResourceLevel.UNKNOWN


def test_gpu_memory_uses_device_wide_free_memory_not_process_allocation(monkeypatch):
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        mem_get_info=lambda device: (2 * 1024**3, 8 * 1024**3),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monitor = ResourceMonitor(SimpleNamespace())

    available, utilization, used, total = monitor.obtener_gpu()

    assert available is True
    assert utilization is None
    assert used == 6.0
    assert total == 8.0
