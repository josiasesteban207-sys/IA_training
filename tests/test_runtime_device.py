import pytest


def test_inspect_hardware_reports_a_valid_device():
    from core.runtime.device import inspect_hardware
    info = inspect_hardware()
    assert info.selected in {"cpu", "cuda", "mps"}
    assert info.cuda_device_count >= 0
    assert isinstance(info.cuda_devices, tuple)
    assert info.to_dict()["selected"] == info.selected


def test_auto_device_is_available():
    from core.runtime.device import detect_device
    assert detect_device("auto").type in {"cpu", "cuda", "mps"}


def test_explicit_cpu_selection():
    from core.runtime.device import detect_device
    assert detect_device("cpu").type == "cpu"


def test_invalid_device_is_rejected():
    from core.runtime.device import detect_device
    with pytest.raises(ValueError):
        detect_device("tpu")


def test_explicit_cuda_fails_clearly_when_unavailable():
    import torch
    from core.runtime.device import detect_device
    if torch.cuda.is_available():
        assert detect_device("cuda").type == "cuda"
    else:
        with pytest.raises(RuntimeError, match="PyTorch no detecta"):
            detect_device("cuda")
