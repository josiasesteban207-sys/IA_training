"Model-family engine interfaces, registry and adapters."
from core.engines.contracts import (
    ModelFamily, TrainingEngine, TrainingRequest, TrainingResult, TrainingStatus,
)
from core.engines.ml import SklearnMLEngine
from core.engines.dl import PyTorchDLEngine
from core.engines.llm import LocalLLMSFTEngine
from core.engines.registry import TrainingEngineRegistry

__all__ = [
    "ModelFamily", "TrainingEngine", "TrainingRequest", "TrainingResult",
    "TrainingStatus", "TrainingEngineRegistry", "SklearnMLEngine",
    "PyTorchDLEngine", "LocalLLMSFTEngine",
]
