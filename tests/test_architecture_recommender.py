import pytest

from core.planning.architecture_recommender import (
    estimate_dense_parameters,
    recommend_tabular_mlp,
)


def test_dense_parameter_count_includes_weights_and_biases():
    assert estimate_dense_parameters(4, (3, 2), 1) == 26


def test_recommendation_is_deterministic_and_respects_parameter_budget():
    first = recommend_tabular_mlp(
        samples=20_000, features=32, outputs=4,
        task="classification", max_parameters=5_000,
    )
    second = recommend_tabular_mlp(
        samples=20_000, features=32, outputs=4,
        task="classification", max_parameters=5_000,
    )

    assert first == second
    assert first.family == "ml"
    assert first.architecture == "tabular_mlp"
    assert first.hidden_layers
    assert first.estimated_parameters <= 5_000


def test_small_dataset_gets_conservative_single_hidden_layer_and_warning():
    result = recommend_tabular_mlp(
        samples=40, features=20, outputs=2, task="classification"
    )

    assert len(result.hidden_layers) == 1
    assert result.warnings
    assert result.confidence == "low"


def test_tiny_budget_uses_linear_fallback_when_possible():
    result = recommend_tabular_mlp(
        samples=500, features=4, outputs=1,
        task="regression", max_parameters=5,
    )

    assert result.hidden_layers == ()
    assert result.estimated_parameters == 5
    assert result.warnings


def test_budget_below_linear_output_is_rejected():
    with pytest.raises(ValueError, match="insuficiente"):
        recommend_tabular_mlp(
            samples=500, features=10, outputs=3,
            task="classification", max_parameters=10,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"samples": 0, "features": 4, "outputs": 1, "task": "regression"},
        {"samples": 10, "features": True, "outputs": 1, "task": "regression"},
        {"samples": 10, "features": 4, "outputs": 1, "task": "unknown"},
        {"samples": 10, "features": 4, "outputs": 1, "task": "regression", "max_parameters": 0},
    ],
)
def test_invalid_recommendation_inputs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        recommend_tabular_mlp(**kwargs)
