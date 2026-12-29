from types import SimpleNamespace

import pytest

from core.training_decision_engine import TrainingDecisionEngine


def engine(*, level="disponible", can_ml=True, can_dl=False, gpu=False, cuda=False):
    hardware = SimpleNamespace(cuda_disponible=cuda)
    resources = SimpleNamespace(
        nivel_recursos=level,
        puede_ml=can_ml,
        puede_dl=can_dl,
        gpu_disponible=gpu,
    )
    return TrainingDecisionEngine(hardware, resources)


def test_small_dataset_selects_ml_when_capacity_is_confirmed():
    decision = engine().decidir("clasificacion", 3000)

    assert decision.tipo_entrenamiento == "ml"
    assert decision.framework == "scikit-learn"
    assert decision.dispositivo == "cpu"


def test_large_dataset_selects_dl_only_when_gpu_capacity_is_confirmed():
    decision = engine(
        can_ml=True, can_dl=True, gpu=True, cuda=True
    ).decidir("clasificacion", 100_000)

    assert decision.tipo_entrenamiento == "dl"
    assert decision.framework == "pytorch"
    assert decision.dispositivo == "cuda"


def test_large_dataset_falls_back_to_ml_when_gpu_is_not_confirmed():
    decision = engine(
        can_ml=True, can_dl=False, gpu=False, cuda=False
    ).decidir("clasificacion", 100_000)

    assert decision.tipo_entrenamiento == "ml"
    assert any("No se confirmó capacidad DL" in item for item in decision.recomendaciones)


@pytest.mark.parametrize("level", ["critico", "critical", "desconocido", "unknown"])
def test_critical_or_unknown_resources_block_planning(level):
    with pytest.raises(RuntimeError, match="Planificación bloqueada"):
        engine(level=level).decidir("clasificacion", 3000)


def test_missing_capacity_metrics_fail_closed():
    with pytest.raises(RuntimeError, match="no hay capacidad"):
        engine(can_ml=False, can_dl=False).decidir("clasificacion", 3000)


def test_dl_requires_both_cuda_and_resource_manager_approval():
    with pytest.raises(RuntimeError, match="no hay capacidad"):
        engine(can_ml=False, can_dl=True, gpu=True, cuda=False).decidir("clasificacion", 80_000)


@pytest.mark.parametrize(
    "dataset_size",
    [-1, 1.5, True, "100"],
)
def test_dataset_size_must_be_non_negative_integer(dataset_size):
    with pytest.raises(ValueError, match="tamano_dataset"):
        engine().decidir("clasificacion", dataset_size)


@pytest.mark.parametrize("precision", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_target_precision_must_be_finite_and_in_unit_interval(precision):
    with pytest.raises(ValueError, match="precision_objetivo"):
        engine().decidir("clasificacion", 100, precision_objetivo=precision)


def test_hybrid_mode_remains_explicitly_blocked():
    with pytest.raises(NotImplementedError, match="híbrida"):
        engine().decidir("clasificacion", 100, permitir_hibrido=True)


def test_high_resource_pressure_adds_warning():
    decision = engine(level="alto").decidir("clasificacion", 1000)

    assert any("carga del sistema es alta" in item for item in decision.recomendaciones)



def test_target_precision_rejects_integer_that_overflows_float():
    with pytest.raises(ValueError, match="precision_objetivo"):
        engine().decidir("clasificacion", 100, precision_objetivo=10**10000)


@pytest.mark.parametrize("level", [None, "", "unknown-level", "critical-ish"])
def test_unrecognized_resource_levels_fail_closed(level):
    with pytest.raises(RuntimeError, match="desconocido o no reconocido"):
        engine(level=level).decidir("clasificacion", 3000)
