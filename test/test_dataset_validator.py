import tempfile
import unittest
from pathlib import Path

from core.dataset_validator import DatasetValidator


class DatasetValidatorTests(unittest.TestCase):
    def test_reports_missing_dataset_without_crashing(self):
        report = DatasetValidator().validar(Path(tempfile.gettempdir()) / "does-not-exist-ai-trainer")
        self.assertFalse(report.valid)
        self.assertTrue(report.errors)

    def test_detects_missing_classes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "test"):
                (root / split / "happy").mkdir(parents=True)
                (root / split / "happy" / "sample.jpg").write_bytes(b"placeholder")
            report = DatasetValidator(required_classes=("happy", "sad")).validar(root, inspect_images=False)
            self.assertFalse(report.valid)
            self.assertEqual(report.missing_classes["train"], ["sad"])
            self.assertEqual(report.train_images, 1)


if __name__ == "__main__":
    unittest.main()
