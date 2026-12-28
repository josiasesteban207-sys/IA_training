import pytest
import torch

from core.runtime.torch_precision import (
    autocast_context,
    create_grad_scaler,
    cuda_memory_snapshot,
    resolve_precision,
)


def test_cpu_auto_resolves_to_float32():
    config = resolve_precision("cpu", "auto")
    assert config.precision == "float32"
    assert not config.autocast_enabled
    assert not config.grad_scaler_enabled


def test_cpu_float32_context_is_valid():
    config = resolve_precision("cpu", "float32")
    with autocast_context(config):
        result = torch.ones(2, 2) @ torch.ones(2, 2)
    assert torch.equal(result, torch.full((2, 2), 2.0))


def test_cpu_float16_is_rejected():
    with pytest.raises(ValueError, match="solo está habilitado para CUDA"):
        resolve_precision("cpu", "float16")


def test_invalid_precision_is_rejected():
    with pytest.raises(ValueError, match="Precisión no válida"):
        resolve_precision("cpu", "int8")


def test_cpu_grad_scaler_is_disabled():
    config = resolve_precision("cpu")
    scaler = create_grad_scaler(config)
    assert not scaler.is_enabled()


def test_cpu_has_no_cuda_memory_snapshot():
    assert cuda_memory_snapshot("cpu") is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA no disponible")
def test_cuda_auto_enables_amp_and_grad_scaler():
    config = resolve_precision("cuda", "auto")
    assert config.precision == "float16"
    assert config.autocast_enabled
    assert config.grad_scaler_enabled
    with autocast_context(config):
        result = torch.ones((16, 16), device="cuda") @ torch.ones((16, 16), device="cuda")
    assert result.device.type == "cuda"
    assert torch.isfinite(result).all().item()
    assert create_grad_scaler(config).is_enabled()
    assert cuda_memory_snapshot("cuda") is not None
