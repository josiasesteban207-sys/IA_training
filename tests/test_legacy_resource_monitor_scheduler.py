from types import SimpleNamespace

import core.resource_monitor as monitor_module
from core.resource_monitor import ResourceLevel, ResourceMonitor
from core.resourcescheduler import ResourceScheduler, SchedulerLevel


def test_capture_builds_snapshot_before_generating_recommendations(monkeypatch):
    hardware = SimpleNamespace(
        cuda_disponible=False, gpu_disponible=False,
        bateria_porcentaje=None, conectado_corriente=None,
        ram_disponible_gb=4.0,
    )
    monitor = ResourceMonitor(hardware)
    monkeypatch.setattr(monitor, "obtener_cpu", lambda: 12.0)
    monkeypatch.setattr(monitor, "obtener_ram", lambda: (30.0, 4.0))
    monkeypatch.setattr(monitor, "obtener_gpu", lambda: (False, None, None, None))
    monkeypatch.setattr(monitor, "obtener_bateria", lambda: (None, None))
    monkeypatch.setattr(monitor, "obtener_disco", lambda: 100.0)

    snapshot = monitor.Capturar()

    assert snapshot.estado_general is ResourceLevel.LOW
    assert snapshot.recomendaciones
    assert monitor.ultimo_snapshot() is snapshot


def test_monitor_reports_unknown_instead_of_zero_when_sensors_fail(monkeypatch):
    hardware = SimpleNamespace(ram_disponible_gb=5.0)
    monitor = ResourceMonitor(hardware)
    monkeypatch.setattr(monitor_module, "time", monitor_module.time)
    monkeypatch.setattr(monitor, "obtener_cpu", lambda: None)
    monkeypatch.setattr(monitor, "obtener_ram", lambda: (None, 5.0))
    monkeypatch.setattr(monitor, "obtener_gpu", lambda: (False, None, None, None))
    monkeypatch.setattr(monitor, "obtener_bateria", lambda: (None, None))
    monkeypatch.setattr(monitor, "obtener_disco", lambda: None)

    snapshot = monitor.Capturar()

    assert snapshot.cpu_percent is None
    assert snapshot.ram_percent is None
    assert snapshot.disk_free_gb is None
    assert snapshot.estado_general is ResourceLevel.UNKNOWN


def test_resource_scheduler_imports_as_package_and_preserves_critical_level(monkeypatch):
    hardware = SimpleNamespace(
        cuda_disponible=False, gpu_disponible=False,
        bateria_porcentaje=None, conectado_corriente=None,
        ram_disponible_gb=2.0,
    )
    scheduler = ResourceScheduler(hardware)
    monkeypatch.setattr(scheduler, "obtener_recursos", lambda: {
        "cpu_percent": 97.0, "ram_percent": 60.0,
        "ram_available_gb": 2.0, "gpu_available": False,
        "gpu_percent": None, "vram_used_gb": None, "vram_total_gb": None,
    })

    result = scheduler.decidir()

    assert result.nivel_recursos is SchedulerLevel.CRITICO
    assert not result.puede_ml
    assert not result.puede_hibrido


def test_scheduler_does_not_infer_free_vram_from_static_hardware_profile(monkeypatch):
    hardware = SimpleNamespace(
        cuda_disponible=True, gpu_disponible=True, gpu_vram_gb=12.0,
        bateria_porcentaje=None, conectado_corriente=None,
        ram_disponible_gb=8.0,
    )
    scheduler = ResourceScheduler(hardware)
    monkeypatch.setattr(scheduler, "obtener_recursos", lambda: {
        "cpu_percent": 20.0, "ram_percent": 30.0,
        "ram_available_gb": 8.0, "gpu_available": True,
        "gpu_percent": None, "vram_used_gb": None, "vram_total_gb": None,
    })

    result = scheduler.calculo()

    assert result.vram_disponible_gb is None
    assert not result.puede_dl
