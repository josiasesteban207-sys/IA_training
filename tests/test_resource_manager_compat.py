from types import SimpleNamespace

from core.resource_manager import ResourceManager


def test_resource_manager_does_not_fake_zero_usage_when_sensors_missing(monkeypatch):
    manager = ResourceManager(SimpleNamespace(ram_disponible_gb=6.0))
    monkeypatch.setattr(manager, "_cpu_usage", lambda: None)
    monkeypatch.setattr(manager, "_memory_usage", lambda: (None, 6.0))
    monkeypatch.setattr(manager, "_gpu_usage", lambda: (False, None, None))

    status = manager.analizar()

    assert status.cpu_uso is None
    assert status.ram_uso is None
    assert status.ram_disponible_gb == 6.0
    assert not status.puede_ml
    assert not status.puede_dl
    assert not status.puede_hibrido


def test_resource_manager_uses_measured_free_vram_and_keeps_gpu_utilization_unknown(monkeypatch):
    manager = ResourceManager(SimpleNamespace(ram_disponible_gb=8.0))
    monkeypatch.setattr(manager, "_cpu_usage", lambda: 30.0)
    monkeypatch.setattr(manager, "_memory_usage", lambda: (40.0, 8.0))
    monkeypatch.setattr(manager, "_gpu_usage", lambda: (True, None, 3.5))

    status = manager.analizar()

    assert status.gpu_disponible
    assert status.gpu_uso is None
    assert status.vram_disponible_gb == 3.5
    assert status.puede_ml
    assert status.puede_dl
    assert not status.puede_hibrido


def test_resource_manager_reports_critical_pressure_without_claiming_capacity(monkeypatch):
    manager = ResourceManager(SimpleNamespace())
    monkeypatch.setattr(manager, "_cpu_usage", lambda: 97.0)
    monkeypatch.setattr(manager, "_memory_usage", lambda: (60.0, 2.0))
    monkeypatch.setattr(manager, "_gpu_usage", lambda: (False, None, None))

    status = manager.analizar()

    assert status.nivel_recursos == "critico"
    assert not status.puede_ml
    assert any("crítico" in item for item in status.recomendaciones)
