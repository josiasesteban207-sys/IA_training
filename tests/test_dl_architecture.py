import pytest

from core.engines.dl_architecture import (
    SUPPORTED_ARCHITECTURES,
    estimate_cnn_parameters,
    normalize_architecture_config,
)


def test_default_architecture_preserves_baseline_definition():
    architecture = normalize_architecture_config({})
    assert architecture == {
        "name": "baseline_cnn_v1",
        "channels": [16, 32, 64],
        "batch_norm": False,
        "dropout": 0.0,
    }
    assert estimate_cnn_parameters(3, architecture) == (
        (3 * 16 * 3 * 3 + 16)
        + (16 * 32 * 3 * 3 + 32)
        + (32 * 64 * 3 * 3 + 64)
        + (64 * 3 + 3)
    )


def test_compact_cnn_v2_normalizes_custom_topology():
    architecture = normalize_architecture_config({
        "architecture": "compact_cnn_v2",
        "architecture_channels": [24, 48, 96],
        "architecture_batch_norm": True,
        "architecture_dropout": 0.2,
    })
    assert architecture["channels"] == [24, 48, 96]
    assert architecture["batch_norm"] is True
    assert architecture["dropout"] == 0.2
    assert estimate_cnn_parameters(4, architecture) > 0


@pytest.mark.parametrize("config", [
    {"architecture": "resnet999"},
    {"architecture": "compact_cnn_v2", "architecture_channels": [4, 16]},
    {"architecture": "compact_cnn_v2", "architecture_channels": [16]},
    {"architecture": "compact_cnn_v2", "architecture_dropout": 0.8},
    {"architecture": "compact_cnn_v2", "architecture_batch_norm": "yes"},
])
def test_invalid_dl_architecture_config_is_rejected(config):
    with pytest.raises((TypeError, ValueError)):
        normalize_architecture_config(config)


def test_supported_architecture_names_are_explicit():
    assert SUPPORTED_ARCHITECTURES == ("baseline_cnn_v1", "compact_cnn_v2")


def test_compact_cnn_v2_builds_expected_output_shape():
    torch = pytest.importorskip("torch")
    from core.engines.dl_architecture import build_cnn

    architecture = normalize_architecture_config({"architecture": "compact_cnn_v2"})
    model = build_cnn(5, architecture)
    output = model(torch.zeros(2, 3, 64, 64))
    assert tuple(output.shape) == (2, 5)
    assert sum(parameter.numel() for parameter in model.parameters()) == estimate_cnn_parameters(5, architecture)
