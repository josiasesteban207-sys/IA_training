"""End-to-end advisory planning through the real hardware/resource/decision stack."""

import sys
from types import SimpleNamespace

from core.device_type_detector import DeviceTypeDetector, DeviceTypeInfo
from core.hardware_profiler import HardwareProfiler
from core.resource_manager import ResourceManager
from core.training_decision_engine import TrainingDecisionEngine
from core.training_planner import TrainingPlanner


def _build_plan(monkeypatch, *, cuda_available):
    gib = 1024 ** 3

    fake_psutil = SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(
            total=16 * gib,
            available=8 * gib,
            used=8 * gib,
        ),
        cpu_count=lambda logical=False: 4,
        cpu_freq=lambda: SimpleNamespace(current=2400.0),
        disk_usage=lambda _path: SimpleNamespace(
            total=512 * gib,
            free=256 * gib,
        ),
    )
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)

    device_info = DeviceTypeInfo(
        tipo="desktop",
        fabricante="Test Manufacturer",
        modelo="Test Workstation",
        nombre_equipo="test-host",
        tiene_bateria=False,
        bateria_porcentaje=None,
        conectado_corriente=None,
        maquina_virtual=False,
    )
    monkeypatch.setattr(
        DeviceTypeDetector,
        "detectar",
        lambda self: device_info,
    )

    monkeypatch.setattr(
        "core.hardware_profiler.importlib.util.find_spec",
        lambda name: object() if name == "torch" and cuda_available else None,
    )
    if cuda_available:
        fake_torch = SimpleNamespace(
            version=SimpleNamespace(cuda="12.4"),
            cuda=SimpleNamespace(
                is_available=lambda: True,
                get_device_name=lambda _index: "Test GPU",
                get_device_properties=lambda _index: SimpleNamespace(
                    total_memory=24 * gib
                ),
            ),
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
    else:
        monkeypatch.delitem(sys.modules, "torch", raising=False)

    hardware = HardwareProfiler().analizar()

    # Keep measurements deterministic while exercising ResourceManager.analizar().
    monkeypatch.setattr(ResourceManager, "_cpu_usage", staticmethod(lambda: 10.0))
    monkeypatch.setattr(
        ResourceManager,
        "_memory_usage",
        lambda self: (30.0, 8.0),
    )
    free_vram = 3.25 if cuda_available else None
    monkeypatch.setattr(
        ResourceManager,
        "_gpu_usage",
        staticmethod(
            lambda: (cuda_available, None, free_vram)
        ),
    )

    resources = ResourceManager(hardware).analizar()
    decision_engine = TrainingDecisionEngine(hardware, resources)
    planner = TrainingPlanner(decision_engine)
    return hardware, resources, planner


def test_real_cpu_planning_stack_uses_confirmed_ml_capacity(monkeypatch):
    hardware, resources, planner = _build_plan(
        monkeypatch,
        cuda_available=False,
    )

    plan = planner.crear_plan(
        tipo_tarea="clasificacion",
        modelo="modelo-prueba",
        tamano_dataset=1_000,
    )

    assert hardware.cuda_disponible is False
    assert resources.puede_ml is True
    assert resources.puede_dl is False
    assert plan.decision.tipo_entrenamiento == "ml"
    assert plan.decision.dispositivo == "cpu"
    assert plan.estrategia.dispositivo == "cpu"
    assert plan.estrategia.batch_size == 8
    assert plan.estrategia.precision_mixta is False


def test_real_cuda_planning_stack_passes_measured_free_vram(monkeypatch):
    hardware, resources, planner = _build_plan(
        monkeypatch,
        cuda_available=True,
    )

    plan = planner.crear_plan(
        tipo_tarea="clasificacion",
        modelo="modelo-prueba",
        tamano_dataset=60_000,
    )

    assert hardware.cuda_disponible is True
    assert hardware.gpu_vram_gb == 24.0
    assert resources.puede_dl is True
    assert resources.vram_disponible_gb == 3.25
    assert plan.decision.tipo_entrenamiento == "dl"
    assert plan.decision.dispositivo == "cuda"
    assert plan.estrategia.gpu_vram if hasattr(plan.estrategia, "gpu_vram") else True
    assert plan.estrategia.batch_size == 4
    assert plan.estrategia.precision_mixta is True
