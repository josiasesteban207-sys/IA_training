"""Validación no destructiva de datasets organizados como ImageFolder."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_CLASSES = (
    "angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DatasetValidationReport:
    root: str
    valid: bool
    train_images: int
    test_images: int
    class_counts: dict[str, dict[str, int]]
    missing_classes: dict[str, list[str]]
    unsupported_files: list[str]
    corrupt_images: list[str]
    errors: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


class DatasetValidator:
    """Comprueba estructura, clases y legibilidad sin modificar archivos."""

    def __init__(self, required_classes: Iterable[str] = DEFAULT_CLASSES) -> None:
        self.required_classes = tuple(required_classes)
        if not self.required_classes or len(set(self.required_classes)) != len(self.required_classes):
            raise ValueError("required_classes debe contener clases únicas.")

    def validar_imagenfolder(self, root: str | Path, inspect_images: bool = True) -> DatasetValidationReport:
        root = Path(root).expanduser().resolve()
        errors: list[str] = []
        unsupported: list[str] = []
        corrupt: list[str] = []
        missing: dict[str, list[str]] = {"train": [], "test": []}
        counts: dict[str, dict[str, int]] = {"train": {}, "test": {}}
        totals = {"train": 0, "test": 0}

        if not root.is_dir():
            errors.append(f"No existe el directorio del dataset: {root}")
            return DatasetValidationReport(str(root), False, 0, 0, counts, missing, unsupported, corrupt, errors)

        for split in ("train", "test"):
            split_dir = root / split
            if not split_dir.is_dir():
                errors.append(f"Falta el directorio obligatorio: {split_dir}")
                continue

            present = {p.name for p in split_dir.iterdir() if p.is_dir()}
            missing[split] = [name for name in self.required_classes if name not in present]
            if missing[split]:
                errors.append(f"Faltan clases en {split}: {', '.join(missing[split])}")

            for class_name in self.required_classes:
                class_dir = split_dir / class_name
                files = [p for p in class_dir.rglob("*") if p.is_file()] if class_dir.is_dir() else []
                valid_images = 0
                for path in files:
                    if path.suffix.lower() not in IMAGE_EXTENSIONS:
                        unsupported.append(str(path))
                        continue
                    if inspect_images:
                        try:
                            from PIL import Image
                            with Image.open(path) as image:
                                image.verify()
                        except ImportError:
                            errors.append("Pillow no está instalado; no se pudo verificar la integridad de imágenes.")
                            inspect_images = False
                        except Exception:
                            corrupt.append(str(path))
                            continue
                    valid_images += 1
                counts[split][class_name] = valid_images
                totals[split] += valid_images
                if valid_images == 0:
                    errors.append(f"La clase '{class_name}' no contiene imágenes válidas en {split}.")

        if corrupt:
            errors.append(f"Se detectaron {len(corrupt)} imágenes corruptas.")
        if totals["train"] == 0 or totals["test"] == 0:
            errors.append("Los conjuntos train y test deben contener imágenes.")

        return DatasetValidationReport(
            root=str(root), valid=not errors,
            train_images=totals["train"], test_images=totals["test"],
            class_counts=counts, missing_classes=missing,
            unsupported_files=unsupported, corrupt_images=corrupt, errors=errors,
        )

    def validar(self, root: str | Path, inspect_images: bool = True) -> DatasetValidationReport:
        return self.validar_imagenfolder(root, inspect_images=inspect_images)
