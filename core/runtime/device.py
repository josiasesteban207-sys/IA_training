"""Hardware discovery and safe local device selection.

CUDA is considered available only when the installed PyTorch build can use it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DeviceInfo:
    requested: str
    selected: str
    cuda_available: bool
    cuda_device_count: int
    cuda_devices: tuple[str, ...]
    mps_available: bool
    torch_version: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def inspect_hardware() -> DeviceInfo:
    """Inspect accelerators through the active PyTorch installation."""
    try:
        import torch
    except ImportError:
        return DeviceInfo("auto", "cpu", False, 0, (), False, None)

    cuda_available = bool(torch.cuda.is_available())
    cuda_count = int(torch.cuda.device_count()) if cuda_available else 0
    cuda_devices = tuple(
        str(torch.cuda.get_device_name(index)) for index in range(cuda_count)
    )
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    mps_available = bool(mps_backend and mps_backend.is_available())
    selected = "cuda" if cuda_available else "mps" if mps_available else "cpu"
    return DeviceInfo(
        "auto", selected, cuda_available, cuda_count, cuda_devices,
        mps_available, str(torch.__version__),
    )


def detect_device(requested: str = "auto"):
    """Return a torch.device after validating an explicit accelerator request."""
    if requested not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("Dispositivo no válido. Usa auto, cpu, cuda o mps.")
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("PyTorch no está instalado; instala el backend requerido.") from error

    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA fue solicitado, pero PyTorch no detecta una GPU CUDA utilizable. "
                "Comprueba la GPU NVIDIA, el controlador y la build CUDA de PyTorch."
            )
        return torch.device("cuda")
    if requested == "mps":
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if not (mps_backend and mps_backend.is_available()):
            raise RuntimeError("MPS fue solicitado, pero no está disponible.")
        return torch.device("mps")
    return torch.device(inspect_hardware().selected)
