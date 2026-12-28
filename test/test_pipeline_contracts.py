"""Contratos de los modos habilitados y del modo híbrido desactivado."""
import unittest

from core.training_mode import TrainingMode
from core.training_engine import TrainerEngine
from core.training_orchestrator import TrainingOrchestrator, TrainingRequest


class FakePipeline:
    def ejecutar_ml(self, **kwargs):
        return {"modo": "ml", "params": kwargs}

    def ejecutar_dl(self, **kwargs):
        return {"modo": "dl", "params": kwargs}


class PipelineContractTests(unittest.TestCase):
    def test_orchestrator_exposes_only_supported_modes(self):
        self.assertEqual(TrainingOrchestrator.modos_disponibles(), ["ml", "dl"])

    def test_orchestrator_dispatches_ml(self):
        result = TrainingOrchestrator(FakePipeline()).entrenar(
            TrainingRequest("ml", {"seed": 42})
        )
        self.assertEqual(result["modo"], "ml")
        self.assertEqual(result["params"]["seed"], 42)

    def test_orchestrator_rejects_hybrid(self):
        with self.assertRaises(NotImplementedError):
            TrainingOrchestrator(FakePipeline()).entrenar(
                TrainingRequest("hybrid", {})
            )

    def test_legacy_engine_rejects_hybrid(self):
        with self.assertRaises(NotImplementedError):
            TrainerEngine().entrenar(TrainingMode.HYBRID, [], [])


if __name__ == "__main__":
    unittest.main()
