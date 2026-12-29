"""Evidence-backed 3D/4D and temporal neural-model visualization."""

from .adapters import SklearnMLPAdapter, TorchModelAdapter
from .onnx_adapter import OnnxModelAdapter
from .projection import rotate_4d, project_4d_to_3d
from .schema import NeuralFieldSnapshot
from .timeline import SnapshotTimeline

__all__ = ["NeuralFieldSnapshot", "OnnxModelAdapter", "SklearnMLPAdapter", "TorchModelAdapter", "SnapshotTimeline", "rotate_4d", "project_4d_to_3d"]
