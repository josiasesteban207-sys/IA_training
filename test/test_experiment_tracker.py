"""Pruebas del registro persistente de experimentos."""
import tempfile
import unittest
from pathlib import Path

from core.experiment_tracker import ExperimentTracker
from config.settings import AppSettings


class ExperimentTrackerTests(unittest.TestCase):
    def test_round_trip_and_status_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            tracker = ExperimentTracker(Path(temp) / "runs" / "experiments.jsonl")
            first = tracker.registrar(
                tarea="clasificacion",
                modelo="RandomForest",
                dataset="iris",
                metricas={"accuracy": 0.9},
                parametros={"seed": 42},
                artefactos={"model": Path(temp) / "model.pkl"},
            )
            tracker.registrar(
                tarea="vision",
                modelo="EmotionCNN",
                dataset="FER-2013",
                estado="experimental",
            )
            self.assertEqual(tracker.obtener(first["id"])["modelo"], "RandomForest")
            self.assertEqual(tracker.contar_por_estado(), {"experimental": 1, "completado": 1})
            self.assertEqual(len(tracker.listar(limit=1)), 1)

    def test_settings_prepare_directories(self):
        with tempfile.TemporaryDirectory() as temp:
            settings = AppSettings.load(temp)
            settings.prepare_directories()
            self.assertTrue(settings.dataset_dir.is_dir())
            self.assertTrue(settings.models_dir.is_dir())
            self.assertTrue(settings.runs_dir.is_dir())


if __name__ == "__main__":
    unittest.main()
