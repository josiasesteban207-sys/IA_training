"""Configuración central y portable de AI_TRAINER."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class AppSettings:
    project_root: Path
    dataset_dir: Path
    models_dir: Path
    runs_dir: Path
    default_device: str = "auto"
    random_seed: int = 42

    @classmethod
    def load(cls, project_root: str | Path | None = None) -> "AppSettings":
        root = Path(project_root or Path(__file__).resolve().parents[1]).expanduser().resolve()
        dataset = Path(os.getenv("AI_TRAINER_DATASET_DIR", root / "dataset")).expanduser()
        models = Path(os.getenv("AI_TRAINER_MODELS_DIR", root / "models")).expanduser()
        runs = Path(os.getenv("AI_TRAINER_RUNS_DIR", root / "runs")).expanduser()
        device = os.getenv("AI_TRAINER_DEVICE", "auto").strip().lower()
        if device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("AI_TRAINER_DEVICE debe ser auto, cpu, cuda o mps.")
        try:
            seed = int(os.getenv("AI_TRAINER_SEED", "42"))
        except ValueError as error:
            raise ValueError("AI_TRAINER_SEED debe ser un entero.") from error
        return cls(root, dataset.resolve(), models.resolve(), runs.resolve(), device, seed)

    def prepare_directories(self) -> None:
        for directory in (self.dataset_dir, self.models_dir, self.runs_dir):
            directory.mkdir(parents=True, exist_ok=True)
