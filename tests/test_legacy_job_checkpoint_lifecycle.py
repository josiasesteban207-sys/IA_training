import json

import pytest

from core.checkpoint_manager import CheckpointManager
from core.training_job_manager import JobStatus, TrainingJobManager


def test_checkpoint_best_selection_is_isolated_per_job_and_persistent(tmp_path):
    manager = CheckpointManager(tmp_path)
    first = manager.registrar("job-a", 1, {"loss": 0.8}, "a-1.pt")
    second = manager.registrar("job-a", 2, {"loss": 0.4}, "a-2.pt")
    other = manager.registrar("job-b", 1, {"loss": 0.2}, "b-1.pt")

    assert manager.establecer_mejor("job-a", 2) is second
    assert manager.establecer_mejor("job-b", 1) is other
    assert manager.obtener_mejor("job-a") is second
    assert manager.obtener_mejor("job-b") is other
    assert not first.es_mejor

    restored = CheckpointManager(tmp_path)
    assert restored.obtener_mejor("job-a").ruta == "a-2.pt"
    assert restored.obtener_mejor("job-b").ruta == "b-1.pt"


def test_checkpoint_unknown_epoch_does_not_return_stale_best(tmp_path):
    manager = CheckpointManager(tmp_path)
    manager.registrar(1, 1, {"loss": 1.0}, "one.pt")
    manager.establecer_mejor(1, 1)

    assert manager.establecer_mejor(2, 99) is None
    assert manager.obtener_mejor(2) is None


def test_checkpoint_rejects_duplicate_epoch_and_non_finite_metrics(tmp_path):
    manager = CheckpointManager(tmp_path)
    manager.registrar(1, 1, {"loss": 0.5}, "one.pt")

    with pytest.raises(ValueError, match="Ya existe"):
        manager.registrar(1, 1, {"loss": 0.4}, "duplicate.pt")
    with pytest.raises(ValueError, match="finita"):
        manager.registrar(1, 2, {"loss": float("nan")}, "bad.pt")


def test_checkpoint_manifest_fails_closed_when_corrupted(tmp_path):
    (tmp_path / "checkpoints.json").write_text("{broken", encoding="utf-8")

    with pytest.raises(ValueError, match="No se pudo cargar"):
        CheckpointManager(tmp_path)


def create_job(manager):
    return manager.crear_job(
        tipo="classification",
        modelo="CNN",
        framework="PyTorch",
        dataset="FER-2013",
        configuracion={"epochs": 3},
    )


def test_job_progress_state_machine_and_completion(tmp_path):
    manager = TrainingJobManager()
    job = create_job(manager)

    assert job.estado is JobStatus.PENDIENTE
    manager.iniciar(job.id)
    manager.actualizar_progreso(job.id, 1, {"loss": 0.8})
    manager.actualizar_progreso(job.id, 3, {"loss": 0.2})
    manager.completar(job.id)

    assert job.estado is JobStatus.COMPLETADO
    assert job.progreso == 100.0
    assert job.metricas["loss"] == 0.2


def test_job_rejects_progress_regression_and_out_of_range_epochs():
    manager = TrainingJobManager()
    job = create_job(manager)
    manager.iniciar(job.id)
    manager.actualizar_progreso(job.id, 2)

    with pytest.raises(ValueError, match="monotónico"):
        manager.actualizar_progreso(job.id, 1)
    with pytest.raises(ValueError, match="monotónico"):
        manager.actualizar_progreso(job.id, 4)


def test_job_cannot_complete_before_all_epochs_or_after_terminal_state():
    manager = TrainingJobManager()
    job = create_job(manager)
    manager.iniciar(job.id)

    with pytest.raises(RuntimeError, match="epoch_total"):
        manager.completar(job.id)

    manager.actualizar_progreso(job.id, 3)
    manager.completar(job.id)
    with pytest.raises(ValueError, match="estado actual"):
        manager.iniciar(job.id)


def test_job_requires_valid_configuration_and_finite_metrics():
    manager = TrainingJobManager()

    with pytest.raises(ValueError, match="entero positivo"):
        manager.crear_job("ml", "CNN", "PyTorch", "data", {"epochs": 0})

    job = create_job(manager)
    manager.iniciar(job.id)
    with pytest.raises(ValueError, match="finita"):
        manager.actualizar_progreso(job.id, 1, {"loss": float("inf")})


def test_job_cancellation_and_error_are_terminal():
    manager = TrainingJobManager()
    cancelled = create_job(manager)
    manager.cancelar(cancelled.id)
    assert cancelled.estado is JobStatus.CANCELADO
    with pytest.raises(RuntimeError):
        manager.cancelar(cancelled.id)

    failed = create_job(manager)
    manager.iniciar(failed.id)
    manager.registrar_error(failed.id, "device unavailable")
    assert failed.estado is JobStatus.ERROR
    assert failed.error == "device unavailable"
