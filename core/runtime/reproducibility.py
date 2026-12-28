"""Explicit reproducibility controls and environment fingerprinting."""
from __future__ import annotations

import platform
import random
import sys
from typing import Any


def apply_reproducibility(seed: int, *, deterministic_algorithms: bool = False) -> dict[str, Any]:
    """Seed available RNGs for a run; optional frameworks remain optional.

    Deterministic algorithms can reduce performance or reject unsupported ops.
    This function changes process-global RNG state and must be called at the
    beginning of an explicitly approved experiment.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed debe ser un entero no negativo.")
    random.seed(seed)
    libraries: dict[str, Any] = {"python": True, "numpy": False, "torch": False}
    try:
        import numpy as np
        np.random.seed(seed)
        libraries["numpy"] = True
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(bool(deterministic_algorithms), warn_only=False)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = bool(deterministic_algorithms)
            torch.backends.cudnn.benchmark = not bool(deterministic_algorithms)
        libraries["torch"] = True
    except ImportError:
        pass
    return {
        "seed": seed,
        "deterministic_algorithms": bool(deterministic_algorithms),
        "seeded_libraries": libraries,
        "cross_hardware_bitwise_guarantee": False,
    }


def environment_fingerprint() -> dict[str, Any]:
    """Return concise software/platform versions without secrets or file paths."""
    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for package in ("numpy", "torch", "scikit-learn", "pillow", "onnx", "onnxruntime", "transformers"):
        try:
            from importlib.metadata import version
            versions[package] = version(package)
        except Exception:
            versions[package] = None
    return {
        "platform": platform.system(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
        "python_implementation": platform.python_implementation(),
        "versions": versions,
    }
