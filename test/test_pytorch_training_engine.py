"""Prueba sintética del motor PyTorch sin necesitar un dataset externo."""
import unittest

import numpy as np
import torch
from torch import nn

from core.pytorch_training_engine import PyTorchTrainingEngine


class PyTorchTrainingEngineTests(unittest.TestCase):
    def test_trains_and_predicts_on_synthetic_data(self):
        rng = np.random.default_rng(7)
        x_train = rng.normal(size=(48, 4)).astype(np.float32)
        y_train = (x_train[:, 0] + x_train[:, 1] > 0).astype(np.int64)
        x_test = rng.normal(size=(12, 4)).astype(np.float32)
        y_test = (x_test[:, 0] + x_test[:, 1] > 0).astype(np.int64)

        model = nn.Sequential(
            nn.Linear(4, 12),
            nn.ReLU(),
            nn.Linear(12, 2),
        )
        engine = PyTorchTrainingEngine()
        result = engine.entrenar(
            modelo=model,
            X_train=x_train,
            y_train=y_train,
            X_test=x_test,
            y_test=y_test,
            epochs=2,
            batch_size=8,
        )

        self.assertEqual(result.estado, "completado")
        self.assertEqual(len(result.predicciones), len(y_test))
        self.assertEqual(len(result.historial), 2)
        self.assertIn(result.dispositivo, {"cpu", "cuda"})
        self.assertEqual(result.precision_mixta, torch.cuda.is_available())


if __name__ == "__main__":
    unittest.main()
