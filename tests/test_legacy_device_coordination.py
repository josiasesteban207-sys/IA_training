from types import SimpleNamespace

import pytest

from core.device_manager import DeviceInfo, DeviceManager, DeviceStatus
from core.device_selector import DeviceSelector
from core.training_coordinator import TrainingCoordinator


def profile():
    return SimpleNamespace(
        sistema="Windows",
        procesador="Intel Core Ultra",
        ram_gb=32.0,
        gpu_nombre="NVIDIA GPU",
        vram_gb=8.0,
        cuda_disponible=True,
        nombre_equipo="LOCAL-DEV",
        tipo_dispositivo="desktop",
        fabricante="OEM",
        modelo_equipo="Workstation",
        tiene_bateria=False,
        bateria_porcentaje=None,
        conectado_corriente=None,
    )


def test_register_local_maps_real_hardware_profile_fields():
    manager = DeviceManager()
    device = manager.registrar_local(profile())

    assert device.nombre == "LOCAL-DEV"
    assert device.sistema_operativo == "Windows"
    assert device.cpu == "Intel Core Ultra"
    assert device.ram_gb == 32.0
    assert device.gpu == "NVIDIA GPU"
    assert device.vram_gb == 8.0
    assert device.cuda is True
    assert device.estado is DeviceStatus.LOCAL
    assert device.autorizado is True


def test_register_rejects_duplicate_ids_and_invalid_capacity():
    manager = DeviceManager()
    item = DeviceInfo(id="remote-1", nombre="Remote")
    manager.registrar(item)
    with pytest.raises(ValueError, match="ya está registrado"):
        manager.registrar(item)
    with pytest.raises(ValueError):
        DeviceInfo(id="bad", nombre="Bad", ram_gb=-1)


def test_device_state_transitions_and_battery_guard():
    manager = DeviceManager()
    device = DeviceInfo(
        id="remote-2", nombre="Laptop", autorizado=True,
        estado=DeviceStatus.AUTORIZADO, tiene_bateria=True,
        bateria_porcentaje=10, conectado_corriente=False,
    )
    manager.registrar(device)
    with pytest.raises(RuntimeError, match="batería"):
        manager.iniciar_entrenamiento(device.id)
    device.conectado_corriente = True
    manager.iniciar_entrenamiento(device.id)
    assert device.estado is DeviceStatus.ENTRENANDO
    manager.finalizar_entrenamiento(device.id)
    assert device.estado is DeviceStatus.AUTORIZADO


def test_selector_uses_one_scoring_path_and_deterministic_ties():
    manager = DeviceManager()
    manager.registrar(DeviceInfo(id="b", nombre="B", ram_gb=16, autorizado=True, estado=DeviceStatus.AUTORIZADO))
    manager.registrar(DeviceInfo(id="a", nombre="A", ram_gb=16, autorizado=True, estado=DeviceStatus.AUTORIZADO))
    selector = DeviceSelector(manager)

    scores = selector.evaluar_dispositivos()
    assert [item.device_id for item in scores] == ["a", "b"]
    assert selector.seleccionar().device_id == "a"
    with pytest.raises(ValueError):
        selector.seleccionar(tipo_entrenamiento="unknown")


def test_coordinator_rolls_back_internal_state_when_device_start_fails():
    manager = DeviceManager()
    device = DeviceInfo(
        id="low-battery", nombre="Laptop", autorizado=True,
        estado=DeviceStatus.AUTORIZADO, tiene_bateria=True,
        bateria_porcentaje=5, conectado_corriente=False,
    )
    manager.registrar(device)
    coordinator = TrainingCoordinator(manager)

    with pytest.raises(RuntimeError):
        coordinator.asignar("train-1", "model-1", device.id)

    assert coordinator.obtener("train-1") is None
    assert not coordinator.modelo_entrenando("model-1")
    assert device.estado is DeviceStatus.AUTORIZADO


def test_coordinator_rejects_duplicate_training_and_releases_exact_reservation():
    manager = DeviceManager()
    device = DeviceInfo(id="remote", nombre="Remote", autorizado=True, estado=DeviceStatus.AUTORIZADO)
    manager.registrar(device)
    coordinator = TrainingCoordinator(manager)
    assignment = coordinator.asignar("train-1", "model-1", device.id)

    assert assignment.estado == "ejecutando"
    with pytest.raises(ValueError):
        coordinator.asignar("train-1", "model-2", device.id)
    with pytest.raises(RuntimeError):
        coordinator.finalizar("missing")
    coordinator.finalizar("train-1")
    assert assignment.estado == "completado"
    assert device.estado is DeviceStatus.AUTORIZADO
    assert not coordinator.modelo_entrenando("model-1")
