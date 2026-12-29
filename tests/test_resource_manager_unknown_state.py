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
