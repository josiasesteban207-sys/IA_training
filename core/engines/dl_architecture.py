"""Configurable, parameter-budgeted CNN architectures for the DL engine.

The default architecture preserves baseline_cnn_v1 checkpoint compatibility.
"""
from __future__ import annotations

from typing import Any


SUPPORTED_ARCHITECTURES = ("baseline_cnn_v1", "compact_cnn_v2")


def normalize_architecture_config(config: Any) -> dict[str, Any]:
    """Validate and normalize the architecture portion of a training config."""
    if not hasattr(config, "get"):
        raise TypeError("La configuración DL debe ser un mapping.")
    name = config.get("architecture", "baseline_cnn_v1")
    if name not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Arquitectura DL no soportada: {name!r}. "
            f"Opciones: {', '.join(SUPPORTED_ARCHITECTURES)}."
        )
    if name == "baseline_cnn_v1":
        return {"name": name, "channels": [16, 32, 64], "batch_norm": False, "dropout": 0.0}

    channels = config.get("architecture_channels", [32, 64, 128])
    if not isinstance(channels, (list, tuple)) or not 2 <= len(channels) <= 5:
        raise ValueError("architecture_channels debe contener entre 2 y 5 anchos.")
    normalized = []
    for index, value in enumerate(channels):
        if isinstance(value, bool) or not isinstance(value, int) or not 8 <= value <= 512:
            raise ValueError(f"architecture_channels[{index}] debe estar entre 8 y 512.")
        normalized.append(value)
    batch_norm = config.get("architecture_batch_norm", True)
    if not isinstance(batch_norm, bool):
        raise TypeError("architecture_batch_norm debe ser booleano.")
    dropout = config.get("architecture_dropout", 0.25)
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
        raise TypeError("architecture_dropout debe ser numérico.")
    if not 0.0 <= float(dropout) < 0.8:
        raise ValueError("architecture_dropout debe estar en [0, 0.8).")
    return {
        "name": name,
        "channels": normalized,
        "batch_norm": batch_norm,
        "dropout": float(dropout),
    }


def estimate_cnn_parameters(num_classes: int, architecture: dict[str, Any]) -> int:
    """Estimate exact trainable parameters for the supported CNN definitions."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes debe ser un entero >= 2.")
    channels = architecture["channels"]
    total = 0
    previous = 3
    for width in channels:
        total += previous * width * 3 * 3 + width  # Conv2d with bias
        if architecture["batch_norm"]:
            total += 2 * width  # BatchNorm affine weight and bias
        previous = width
    total += previous * num_classes + num_classes
    return total


def build_cnn(num_classes: int, architecture: dict[str, Any]):
    """Construct the selected CNN without importing torch until called."""
    import torch.nn as nn

    if architecture["name"] == "baseline_cnn_v1":
        return nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, num_classes),
        )

    layers = []
    previous = 3
    for width in architecture["channels"]:
        layers.append(nn.Conv2d(previous, width, kernel_size=3, padding=1, bias=True))
        if architecture["batch_norm"]:
            layers.append(nn.BatchNorm2d(width))
        layers.extend((nn.ReLU(inplace=True), nn.MaxPool2d(2)))
        previous = width
    layers.extend((nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()))
    if architecture["dropout"]:
        layers.append(nn.Dropout(p=architecture["dropout"]))
    layers.append(nn.Linear(previous, num_classes))
    return nn.Sequential(*layers)
