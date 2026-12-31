"""Model-family engine interfaces with lazy optional framework adapters.

Importing contracts or the registry must not require heavyweight optional
training dependencies such as PyTorch or Transformers.
"""
from core.engines.contracts import (
    ModelFamily, TrainingEngine, TrainingRequest, TrainingResult, TrainingStatus,
)
from core.engines.registry import TrainingEngineRegistry

__all__ = [
    "ModelFamily", "TrainingEngine", "TrainingRequest", "TrainingResult",
    "TrainingStatus", "TrainingEngineRegistry", "SklearnMLEngine",
    "PyTorchDLEngine", "LocalLLMSFTEngine",
]


def __getattr__(name: str):
    if name == "SklearnMLEngine":
        from core.engines.ml import SklearnMLEngine
        return SklearnMLEngine
    if name == "PyTorchDLEngine":
        from core.engines.dl import PyTorchDLEngine
        return PyTorchDLEngine
    if name == "LocalLLMSFTEngine":
        from core.engines.llm import LocalLLMSFTEngine
        return LocalLLMSFTEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
