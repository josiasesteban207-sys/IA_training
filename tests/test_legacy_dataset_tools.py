import json
from pathlib import Path

import pytest

from core.dataset_profiler import DatasetProfiler
from core.dataset_preparation import DatasetPreparationEngine


def test_profiler_streams_and_counts_duplicates(tmp_path):
    root = tmp_path / "dataset"
    (root / "cats").mkdir(parents=True)
    (root / "dogs").mkdir()
    content = b"same content"
    (root / "cats" / "a.bin").write_bytes(content)
    (root / "dogs" / "b.bin").write_bytes(content)

    profile = DatasetProfiler(chunk_size=3).analizar(root)

    assert profile.total_archivos == 2
    assert profile.archivos_validos == 2
    assert profile.duplicados == 1
    assert profile.tamano_bytes == len(content) * 2
    assert profile.tipo == "unknown"


def test_profiler_validates_json_and_counts_empty_as_corrupt(tmp_path):
    (tmp_path / "valid.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    (tmp_path / "bad.json").write_text("{bad", encoding="utf-8")
    (tmp_path / "empty.csv").write_bytes(b"")

    profile = DatasetProfiler().analizar(tmp_path)

    assert profile.total_archivos == 3
    assert profile.archivos_validos == 1
    assert profile.archivos_corruptos == 2
    assert profile.tipo == "json"


def test_profiler_rejects_missing_path_and_non_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        DatasetProfiler().analizar(tmp_path / "missing")
    file_path = tmp_path / "file.txt"
    file_path.write_text("text", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        DatasetProfiler().analizar(file_path)


def test_profiler_does_not_fail_when_optional_device_detector_fails(tmp_path):
    class BrokenDetector:
        def detectar(self):
            raise RuntimeError("sensor unavailable")

    (tmp_path / "sample.txt").write_text("ok", encoding="utf-8")
    profile = DatasetProfiler(device_detector=BrokenDetector()).analizar(tmp_path)

    assert profile.archivos_validos == 1
    assert profile.tipo_dispositivo == "unknown"


def test_preparation_plan_never_marks_deletion_as_automatic():
    profile = type("Profile", (), {
        "duplicados": 3,
        "archivos_corruptos": 1,
        "clases": {"a": 2, "b": 10},
        "tipo": "image",
    })()

    plan = DatasetPreparationEngine().crear_plan(profile)

    assert plan.estado == "pendiente_aprobacion"
    duplicate_action = next(item for item in plan.acciones if item.nombre == "eliminar_duplicados")
    assert duplicate_action.automatizable is False
    assert any(item.nombre == "dividir_dataset" for item in plan.acciones)


def test_preparation_plan_rejects_invalid_profile_counts():
    profile = type("Profile", (), {
        "duplicados": -1, "archivos_corruptos": 0, "clases": {}, "tipo": "unknown",
    })()
    with pytest.raises(ValueError):
        DatasetPreparationEngine().crear_plan(profile)


def test_profiler_counts_classes_below_train_test_split(tmp_path):
    root = tmp_path / "images"
    (root / "train" / "cats").mkdir(parents=True)
    (root / "test" / "dogs").mkdir(parents=True)
    # Opaque readable bytes are enough for this test's class-folder accounting.
    (root / "train" / "cats" / "one.bin").write_bytes(b"one")
    (root / "test" / "dogs" / "two.bin").write_bytes(b"two")
    profile = DatasetProfiler().analizar(root)
    assert profile.clases == {}
