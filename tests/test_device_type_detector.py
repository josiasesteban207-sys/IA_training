import sys
from types import ModuleType, SimpleNamespace

import pytest

from core.device_type_detector import DeviceTypeDetector


def detect_windows_device(monkeypatch, manufacturer, model, battery=None):
    monkeypatch.setattr("platform.system", lambda: "Windows")
    monkeypatch.setattr("platform.node", lambda: "test-host")

    wmi = ModuleType("wmi")
    wmi.WMI = lambda: SimpleNamespace(
        Win32_ComputerSystem=lambda: [
            SimpleNamespace(Manufacturer=manufacturer, Model=model)
        ]
    )
    psutil = ModuleType("psutil")
    psutil.sensors_battery = lambda: battery
    monkeypatch.setitem(sys.modules, "wmi", wmi)
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    return DeviceTypeDetector().detectar()


def test_microsoft_surface_is_not_misclassified_as_virtual_machine(monkeypatch):
    battery = SimpleNamespace(percent=76.0, power_plugged=True)
    result = detect_windows_device(
        monkeypatch, "Microsoft Corporation", "Surface Laptop 6", battery
    )
    assert result.maquina_virtual is False
    assert result.tipo == "laptop"
    assert result.fabricante == "Microsoft Corporation"


@pytest.mark.parametrize(
    ("manufacturer", "model"),
    [
        ("VMware, Inc.", "VMware Virtual Platform"),
        ("Microsoft Corporation", "Virtual Machine"),
        ("QEMU", "Standard PC"),
        ("innotek GmbH", "VirtualBox"),
        ("Microsoft Corporation", "Hyper-V UEFI Release v4.1"),
    ],
)
def test_explicit_hypervisor_identifiers_are_detected(monkeypatch, manufacturer, model):
    result = detect_windows_device(monkeypatch, manufacturer, model)
    assert result.maquina_virtual is True
    assert result.tipo == "virtual"


def test_physical_desktop_without_battery_remains_desktop(monkeypatch):
    result = detect_windows_device(monkeypatch, "Dell Inc.", "Precision Tower")
    assert result.maquina_virtual is False
    assert result.tipo == "desktop"
