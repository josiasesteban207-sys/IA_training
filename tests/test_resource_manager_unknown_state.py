from types import SimpleNamespace

import pytest

from core.resource_manager import ResourceManager


def test_missing_all_resource_sensors_produces_unknown_level(monkeypatch):
    monkeypatch.setattr(
        ResourceManager, "_cpu_usage", staticmethod(lambda: None)
    )
    monkeypatch.setattr(
        ResourceManager, "_memory_usage", lambda self: (None, None)
    )
    monkeypatch.setattr(
        ResourceManager, "_gpu_usage", staticmethod(lambda: (False, None, None))
    )

    status = ResourceManager(SimpleNamespace()).analizar()

    assert status.nivel_recursos == "desconocido"
    assert status.puede_ml is False
    assert status.puede_dl is False
    assert any("no hay métricas válidas" in item for item in status.recomendaciones)


@pytest.mark.parametrize(
    "values",
    [
        (None, None, None),
        (float("nan"), None, None),
        (float("inf"), float("-inf"), None),
        (True, "unknown", None),
    ],
)
def test_level_is_unknown_without_any_valid_percentage(values):
    assert ResourceManager._level(*values) == "desconocido"


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((20.0, None, None), "disponible"),
        ((None, 62.0, None), "moderado"),
        ((None, None, 84.0), "alto"),
        ((12.0, 95.0, None), "critico"),
    ],
)
def test_level_uses_any_valid_observed_percentage(values, expected):
    assert ResourceManager._level(*values) == expected


def test_invalid_measurement_does_not_override_a_valid_measurement():
    assert ResourceManager._level(float("nan"), 35.0, None) == "disponible"


@pytest.mark.parametrize("cpu_value", [float("nan"), float("inf"), -1.0, 101.0, True])
def test_cpu_usage_rejects_invalid_percentages(monkeypatch, cpu_value):
    fake_psutil = SimpleNamespace(cpu_percent=lambda interval: cpu_value)
    monkeypatch.setitem(__import__("sys").modules, "psutil", fake_psutil)
    assert ResourceManager._cpu_usage() is None


def test_memory_usage_rejects_invalid_percent_but_keeps_valid_available_ram(monkeypatch):
    gib = 1024 ** 3
    fake_psutil = SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(
            percent=float("nan"), total=16 * gib, available=6 * gib
        )
    )
    monkeypatch.setitem(__import__("sys").modules, "psutil", fake_psutil)

    usage, available = ResourceManager(SimpleNamespace())._memory_usage()

    assert usage is None
    assert available == 6.0


@pytest.mark.parametrize("free_bytes", [float("nan"), float("inf"), -1, True])
def test_gpu_usage_does_not_publish_invalid_free_vram(monkeypatch, free_bytes):
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            mem_get_info=lambda device: (free_bytes, 8 * 1024 ** 3),
        )
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    assert ResourceManager._gpu_usage() == (True, None, None)


def test_cuda_detection_is_preserved_when_vram_telemetry_fails(monkeypatch):
    def fail_mem_get_info(device):
        raise RuntimeError("CUDA telemetry temporarily unavailable")

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            mem_get_info=fail_mem_get_info,
        )
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    assert ResourceManager._gpu_usage() == (True, None, None)


def test_cuda_detection_is_preserved_when_current_device_fails(monkeypatch):
    def fail_current_device():
        raise RuntimeError("CUDA device query failed")

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=fail_current_device,
            mem_get_info=lambda device: (4 * 1024 ** 3, 8 * 1024 ** 3),
        )
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    assert ResourceManager._gpu_usage() == (True, None, None)


def test_cuda_unavailable_is_still_reported_as_unavailable(monkeypatch):
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    assert ResourceManager._gpu_usage() == (False, None, None)


def test_invalid_free_vram_never_confirms_dl_capacity(monkeypatch):
    monkeypatch.setattr(ResourceManager, "_cpu_usage", staticmethod(lambda: 10.0))
    monkeypatch.setattr(
        ResourceManager, "_memory_usage", lambda self: (20.0, 8.0)
    )
    monkeypatch.setattr(
        ResourceManager, "_gpu_usage", staticmethod(lambda: (True, None, float("inf")))
    )

    status = ResourceManager(SimpleNamespace()).analizar()

    assert status.puede_dl is False
    assert status.vram_disponible_gb is None


@pytest.mark.parametrize("available_ram", [None, 0.0, -1.0, float("nan"), float("inf"), True])
def test_missing_or_invalid_available_ram_never_confirms_capacity(monkeypatch, available_ram):
    monkeypatch.setattr(ResourceManager, "_cpu_usage", staticmethod(lambda: 10.0))
    monkeypatch.setattr(
        ResourceManager, "_memory_usage", lambda self: (20.0, available_ram)
    )
    monkeypatch.setattr(
        ResourceManager, "_gpu_usage", staticmethod(lambda: (True, None, 8.0))
    )

    status = ResourceManager(SimpleNamespace()).analizar()

    assert status.puede_ml is False
    assert status.puede_dl is False


def test_invalid_ram_is_not_exposed_in_resource_status(monkeypatch):
    monkeypatch.setattr(ResourceManager, "_cpu_usage", staticmethod(lambda: 10.0))
    monkeypatch.setattr(
        ResourceManager, "_memory_usage", lambda self: (20.0, float("inf"))
    )
    monkeypatch.setattr(
        ResourceManager, "_gpu_usage", staticmethod(lambda: (False, None, None))
    )

    status = ResourceManager(SimpleNamespace()).analizar()

    assert status.ram_disponible_gb is None
    assert status.puede_ml is False


def test_memory_usage_does_not_fall_back_to_stale_hardware_snapshot(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "psutil", None)
    manager = ResourceManager(SimpleNamespace(ram_disponible_gb=12.0))

    usage, available = manager._memory_usage()

    assert usage is None
    assert available is None


@pytest.mark.parametrize(
    ("cpu_usage", "ram_usage"),
    [
        (None, 20.0),
        (95.0, 20.0),
        (20.0, None),
        (20.0, 95.0),
    ],
)
def test_dl_requires_confirmed_cpu_and_ram_headroom(monkeypatch, cpu_usage, ram_usage):
    monkeypatch.setattr(
        ResourceManager, "_cpu_usage", staticmethod(lambda: cpu_usage)
    )
    monkeypatch.setattr(
        ResourceManager, "_memory_usage", lambda self: (ram_usage, 8.0)
    )
    monkeypatch.setattr(
        ResourceManager, "_gpu_usage", staticmethod(lambda: (True, None, 8.0))
    )

    status = ResourceManager(SimpleNamespace()).analizar()

    assert status.puede_dl is False


def test_memory_usage_rejects_available_bytes_above_total(monkeypatch):
    gib = 1024 ** 3
    fake_psutil = SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(
            percent=20.0, total=8 * gib, available=9 * gib
        )
    )
    monkeypatch.setitem(__import__("sys").modules, "psutil", fake_psutil)

    usage, available = ResourceManager(SimpleNamespace())._memory_usage()

    assert usage == 20.0
    assert available is None


@pytest.mark.parametrize(
    ("free_bytes", "total_bytes"),
    [
        (9 * 1024 ** 3, 8 * 1024 ** 3),
        (1 * 1024 ** 3, float("nan")),
        (1 * 1024 ** 3, 0),
    ],
)
def test_gpu_usage_rejects_free_memory_above_or_without_total(
    monkeypatch, free_bytes, total_bytes
):
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            mem_get_info=lambda device: (free_bytes, total_bytes),
        )
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    assert ResourceManager._gpu_usage() == (True, None, None)
