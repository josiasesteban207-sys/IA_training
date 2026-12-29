import json

import pytest

from core.model_registry import ModelRegistry


def register(registry, name="FER emotion"):
    return registry.registrar(
        nombre=name,
        framework="PyTorch",
        arquitectura="CNN",
        dataset="FER-2013",
        version="1.0",
        metricas={"accuracy": 0.91, "macro_f1": 0.88},
        ruta_modelo="artifacts/fer/model.pt",
    )


def test_model_registry_persists_records_across_instances(tmp_path):
    first = ModelRegistry(tmp_path)
    record = register(first)

    second = ModelRegistry(tmp_path)
    restored = second.obtener(record.id)

    assert restored is not None
    assert restored.nombre == "FER emotion"
    assert restored.metricas == {"accuracy": 0.91, "macro_f1": 0.88}
    assert restored.ruta_modelo == "artifacts/fer/model.pt"


def test_model_registry_persists_status_and_monotonic_ids(tmp_path):
    first = ModelRegistry(tmp_path)
    model = register(first)
    first.cambiar_estado(model.id, "validado")

    second = ModelRegistry(tmp_path)
    next_model = register(second, "Second model")

    assert second.obtener(model.id).estado == "validado"
    assert next_model.id == model.id + 1


def test_model_registry_rejects_non_finite_metrics(tmp_path):
    registry = ModelRegistry(tmp_path)

    with pytest.raises(ValueError, match="finita"):
        registry.registrar("bad", "PyTorch", "CNN", "data", "1", {"loss": float("nan")})


def test_model_registry_fails_closed_on_corrupt_catalog(tmp_path):
    (tmp_path / "registry.json").write_text("{broken", encoding="utf-8")

    with pytest.raises(ValueError, match="cargar"):
        ModelRegistry(tmp_path)


def test_model_registry_does_not_advance_id_after_failed_validation(tmp_path):
    registry = ModelRegistry(tmp_path)

    with pytest.raises(ValueError):
        registry.registrar("", "PyTorch", "CNN", "data", "1", {})

    record = register(registry)
    assert record.id == 1


def test_model_registry_writes_versioned_json(tmp_path):
    registry = ModelRegistry(tmp_path)
    register(registry)

    payload = json.loads((tmp_path / "registry.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert len(payload["models"]) == 1
