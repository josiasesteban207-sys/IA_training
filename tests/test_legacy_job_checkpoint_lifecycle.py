import pytest

from core.checkpoint_manager import CheckpointManager
from core.training_job_manager import JobStatus, TrainingJobManager


def test_checkpoint_best_selection_is_isolated_per_job_and_persistent(tmp_path):
    manager = CheckpointManager(tmp_path)
    first = manager.registrar("job-a", 1, {"loss": 0.8}, "a-1.pt")
    second = manager.registrar("job-a", 2, {"loss": 0.4}, "a-2.pt")
    other = manager.registrar("job-b", 1, {"loss": 0.2}, "b-1.pt")
    assert manager.establecer_mejor("job-a", 2).epoch == second.epoch
    assert manager.establecer_mejor("job-b", 1).epoch == other.epoch
    assert manager.obtener_mejor("job-a").epoch == second.epoch
    assert manager.obtener_mejor("job-b").epoch == other.epoch
    assert not manager.obtener("job-a")[0].es_mejor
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


def test_checkpoint_returned_objects_are_isolated(tmp_path):
    manager = CheckpointManager(tmp_path)
    returned = manager.registrar("job-a", 1, {"loss": 0.5}, "model.pt")
    returned.ruta = "changed.pt"
    returned.metricas["loss"] = 99
    stored = manager.obtener("job-a")[0]
    assert stored.ruta == "model.pt"
    assert stored.metricas["loss"] == 0.5


def test_checkpoint_collection_and_best_are_isolated(tmp_path):
    manager = CheckpointManager(tmp_path)
    manager.registrar("job-a", 1, {"loss": 0.5}, "model.pt")
    manager.establecer_mejor("job-a", 1)
    snapshot = manager.checkpoints
    snapshot["job-a"][0].ruta = "changed.pt"
    snapshot["job-a"].clear()
    best = manager.obtener_mejor("job-a")
    best.es_mejor = False
    assert manager.obtener("job-a")[0].ruta == "model.pt"
    assert manager.obtener_mejor("job-a").es_mejor


def create_job(manager):
    return manager.crear_job(
        tipo="classification", modelo="CNN", framework="PyTorch",
        dataset="FER-2013", configuracion={"epochs": 3},
    )


def test_job_progress_state_machine_and_completion():
    manager = TrainingJobManager()
    job = create_job(manager)
    assert job.estado is JobStatus.PENDIENTE
    manager.iniciar(job.id)
    manager.actualizar_progreso(job.id, 1, {"loss": 0.8})
    manager.actualizar_progreso(job.id, 3, {"loss": 0.2})
    completed = manager.completar(job.id)
    assert completed.estado is JobStatus.COMPLETADO
    assert completed.progreso == 100.0
    assert completed.metricas["loss"] == 0.2
    assert manager.obtener(job.id).estado is JobStatus.COMPLETADO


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
    cancelled = manager.cancelar(cancelled.id)
    assert cancelled.estado is JobStatus.CANCELADO
    with pytest.raises(RuntimeError):
        manager.cancelar(cancelled.id)
    failed = create_job(manager)
    manager.iniciar(failed.id)
    failed = manager.registrar_error(failed.id, "device unavailable")
    assert failed.estado is JobStatus.ERROR
    assert failed.error == "device unavailable"


def test_job_returned_objects_and_nested_config_are_isolated():
    manager = TrainingJobManager()
    job = manager.crear_job(
        "classification", "CNN", "PyTorch", "dataset",
        {"epochs": 3, "options": {"batch_size": 8}},
    )
    job.configuracion["options"]["batch_size"] = 999
    job.estado = JobStatus.COMPLETADO
    stored = manager.obtener(job.id)
    assert stored.configuracion["options"]["batch_size"] == 8
    assert stored.estado is JobStatus.PENDIENTE


def test_job_input_configuration_is_deep_copied():
    manager = TrainingJobManager()
    config = {"epochs": 3, "options": {"batch_size": 8}}
    job = manager.crear_job("classification", "CNN", "PyTorch", "dataset", config)
    config["options"]["batch_size"] = 999
    assert manager.obtener(job.id).configuracion["options"]["batch_size"] == 8


def test_job_list_returns_defensive_snapshots():
    manager = TrainingJobManager()
    job = create_job(manager)
    manager.listar()[0].estado = JobStatus.COMPLETADO
    assert manager.obtener(job.id).estado is JobStatus.PENDIENTE


def test_job_ids_are_strictly_validated_and_unknown_jobs_raise():
    manager = TrainingJobManager()
    for invalid in (True, 0, "1"):
        with pytest.raises(ValueError):
            manager.obtener(invalid)
    with pytest.raises(ValueError, match="Job no encontrado"):
        manager.obtener(999)
    with pytest.raises(ValueError, match="Job no encontrado"):
        manager.iniciar(999)


def test_job_metrics_reject_duplicate_normalized_names():
    manager = TrainingJobManager()
    job = create_job(manager)
    manager.iniciar(job.id)
    with pytest.raises(ValueError, match="duplicado"):
        manager.actualizar_progreso(job.id, 1, {"loss": 0.5, " loss ": 0.4})

def test_checkpoint_rejects_integer_metrics_that_overflow_float(tmp_path):
    manager = CheckpointManager(tmp_path)
    with pytest.raises(ValueError, match="finita"):
        manager.registrar("job-a", 1, {"loss": 10**10000}, "model.pt")


def test_job_rejects_integer_metrics_that_overflow_float():
    manager = TrainingJobManager()
    job = create_job(manager)
    manager.iniciar(job.id)
    with pytest.raises(ValueError, match="finita"):
        manager.actualizar_progreso(job.id, 1, {"loss": 10**10000})


def test_job_rejects_configuration_values_that_cannot_be_deep_copied():
    class Uncopyable:
        def __deepcopy__(self, memo):
            raise RuntimeError("copy is disabled")

    manager = TrainingJobManager()
    with pytest.raises(ValueError, match="copiarse de forma segura"):
        manager.crear_job(
            "classification", "CNN", "PyTorch", "dataset",
            {"epochs": 1, "extension": Uncopyable()},
        )


def test_checkpoint_registration_rolls_back_when_atomic_replace_fails(tmp_path, monkeypatch):
    manager = CheckpointManager(tmp_path)
    manager.registrar("job-a", 1, {"loss": 0.8}, "epoch-1.pt")
    original_manifest = manager.manifest_path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr("core.checkpoint_manager.os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        manager.registrar("job-a", 2, {"loss": 0.4}, "epoch-2.pt")

    assert [item.epoch for item in manager.obtener("job-a")] == [1]
    assert manager.manifest_path.read_bytes() == original_manifest
    assert list(tmp_path.glob(".checkpoints-*.tmp")) == []


def test_best_checkpoint_selection_rolls_back_when_atomic_replace_fails(tmp_path, monkeypatch):
    manager = CheckpointManager(tmp_path)
    manager.registrar("job-a", 1, {"loss": 0.8}, "epoch-1.pt")
    manager.registrar("job-a", 2, {"loss": 0.4}, "epoch-2.pt")
    manager.establecer_mejor("job-a", 1)
    original_manifest = manager.manifest_path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr("core.checkpoint_manager.os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        manager.establecer_mejor("job-a", 2)

    checkpoints = manager.obtener("job-a")
    assert [item.es_mejor for item in checkpoints] == [True, False]
    assert manager.obtener_mejor("job-a").epoch == 1
    assert manager.manifest_path.read_bytes() == original_manifest
    assert list(tmp_path.glob(".checkpoints-*.tmp")) == []
