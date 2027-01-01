import pytest
from types import SimpleNamespace

from core.training_planner import TrainingPlanner
from core.training_strategy import TrainingStrategyPlanner


class FakeDecisionEngine:
    def __init__(self, device="cuda", free_vram=3.0, free_ram=12.0):
        self.hardware = SimpleNamespace(
            gpu_vram_gb=24.0,
            ram_disponible_gb=16.0,
            nucleos_logicos=8,
        )
        self.resources = SimpleNamespace(
            vram_disponible_gb=free_vram,
            ram_disponible_gb=free_ram,
        )
        self.device = device

    def decidir(self, **kwargs):
        return SimpleNamespace(
            tipo_entrenamiento="dl" if self.device == "cuda" else "ml",
            framework="pytorch" if self.device == "cuda" else "scikit-learn",
            dispositivo=self.device,
        )


class CaptureStrategy:
    def crear_estrategia(self, **kwargs):
        return kwargs


def test_planner_passes_free_vram_instead_of_total_vram():
    engine = FakeDecisionEngine(free_vram=3.25)
    result = TrainingPlanner(engine, CaptureStrategy()).crear_plan(
        "clasificacion", "modelo", 60_000
    )
    assert result.estrategia["gpu_vram"] == 3.25
    assert result.estrategia["gpu_vram"] != engine.hardware.gpu_vram_gb


def test_planner_blocks_cuda_when_free_vram_is_unknown():
    engine = FakeDecisionEngine(free_vram=None)
    with pytest.raises(RuntimeError, match="VRAM disponible"):
        TrainingPlanner(engine, CaptureStrategy()).crear_plan(
            "clasificacion", "modelo", 60_000
        )


def test_cpu_plan_does_not_claim_gpu_memory():
    engine = FakeDecisionEngine(device="cpu", free_vram=None)
    result = TrainingPlanner(engine, CaptureStrategy()).crear_plan(
        "clasificacion", "modelo", 1000
    )
    assert result.estrategia["gpu_vram"] == 0.0


def test_strategy_reduces_batch_for_low_free_vram():
    planner = TrainingStrategyPlanner()
    result = planner.crear_estrategia(
        "dl", "pytorch", "modelo", "cuda", 3.0, 12.0, 8, 60_000
    )
    assert result.batch_size == 4
    assert result.precision_mixta is True


def test_strategy_rejects_non_finite_resource_values():
    planner = TrainingStrategyPlanner()
    with pytest.raises(ValueError, match="gpu_vram"):
        planner.crear_estrategia(
            "dl", "pytorch", "modelo", "cuda", float("nan"), 12.0, 8, 100
        )


def test_strategy_keeps_hybrid_training_disabled():
    planner = TrainingStrategyPlanner()
    with pytest.raises(NotImplementedError, match="híbrido"):
        planner.crear_estrategia(
            "hibrido", "pytorch", "modelo", "cuda", 8.0, 12.0, 8, 100
        )


@pytest.mark.parametrize("dataset_size", [-1, True, 2.5])
def test_strategy_rejects_invalid_dataset_size(dataset_size):
    planner = TrainingStrategyPlanner()
    with pytest.raises(ValueError, match="tamano_dataset"):
        planner.crear_estrategia(
            "ml", "scikit-learn", "modelo", "cpu", 0.0, 8.0, 4, dataset_size
        )


def test_strategy_rejects_integer_resource_and_precision_overflow():
    planner = TrainingStrategyPlanner()
    with pytest.raises(ValueError, match="gpu_vram"):
        planner.crear_estrategia(
            "dl", "pytorch", "modelo", "cuda", 10**10000, 12.0, 8, 100
        )
    with pytest.raises(ValueError, match="precision_objetivo"):
        planner.crear_estrategia(
            "ml", "scikit-learn", "modelo", "cpu", 0.0, 8.0, 4, 100,
            precision_objetivo=10**10000,
        )


@pytest.mark.parametrize(
    "free_vram",
    [float("nan"), float("inf"), pytest.param(10**10000, id="oversized-integer")],
)
def test_planner_blocks_non_finite_or_overflowing_free_vram(free_vram):
    engine = FakeDecisionEngine(free_vram=free_vram)
    with pytest.raises(RuntimeError, match="VRAM disponible"):
        TrainingPlanner(engine, CaptureStrategy()).crear_plan(
            "clasificacion", "modelo", 60_000
        )


@pytest.mark.parametrize("free_ram", [None, 0.0, -1.0, float("nan"), float("inf"), True])
def test_planner_blocks_when_current_available_ram_is_invalid(free_ram):
    engine = FakeDecisionEngine(device="cpu", free_ram=free_ram)
    # A valid but potentially stale hardware snapshot must not override
    # the missing current resource measurement.
    engine.hardware.ram_disponible_gb = 16.0
    with pytest.raises(RuntimeError, match="RAM disponible actual"):
        TrainingPlanner(engine, CaptureStrategy()).crear_plan(
            "clasificacion", "modelo", 1000
        )


@pytest.mark.parametrize(
    ("training_type", "framework", "device", "vram"),
    [
        ("ml", "pytorch", "cpu", 0.0),
        ("dl", "scikit-learn", "cuda", 8.0),
        ("dl", "tensorflow", "cuda", 8.0),
    ],
)
def test_strategy_rejects_incompatible_training_framework(
    training_type, framework, device, vram
):
    planner = TrainingStrategyPlanner()
    with pytest.raises(ValueError, match="requiere framework"):
        planner.crear_estrategia(
            training_type, framework, "modelo", device, vram, 12.0, 8, 100
        )


def test_strategy_accepts_supported_ml_framework_pair():
    result = TrainingStrategyPlanner().crear_estrategia(
        "ml", "scikit-learn", "modelo", "cpu", 0.0, 12.0, 8, 100
    )
    assert result.tipo_entrenamiento == "ml"
    assert result.framework == "scikit-learn"


def test_strategy_accepts_supported_dl_framework_pair():
    result = TrainingStrategyPlanner().crear_estrategia(
        "dl", "pytorch", "modelo", "cuda", 8.0, 12.0, 8, 100
    )
    assert result.tipo_entrenamiento == "dl"
    assert result.framework == "pytorch"
