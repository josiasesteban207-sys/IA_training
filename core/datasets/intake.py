"""Safe, read-only local file intake and engine compatibility profiling."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TEXT_EXTENSIONS = {".txt", ".md"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | TEXT_EXTENSIONS | {".csv", ".json", ".jsonl", ".onnx"}


@dataclass(frozen=True)
class IntakeFile:
    relative_path: str
    format: str
    size_bytes: int
    sha256: str | None
    valid: bool
    error: str | None = None


@dataclass(frozen=True)
class DataIntakeReport:
    detected_format: str
    candidate_families: tuple[str, ...]
    total_files: int
    valid_files: int
    rejected_files: int
    total_bytes: int
    dataset_sha256: str
    files: tuple[IntakeFile, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DataIntakeService:
    """Inspect local files without modifying, extracting, executing, or uploading them.

    The report is a format/compatibility preflight, not proof that a dataset is
    semantically correct for a particular model. The selected engine must still
    perform its own validation before training.
    """

    def __init__(
        self,
        *,
        max_files: int = 100_000,
        max_file_bytes: int = 512 * 1024 * 1024,
        max_total_bytes: int = 8 * 1024 * 1024 * 1024,
        chunk_size: int = 1024 * 1024,
    ) -> None:
        for name, value in (
            ("max_files", max_files),
            ("max_file_bytes", max_file_bytes),
            ("max_total_bytes", max_total_bytes),
            ("chunk_size", chunk_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} debe ser un entero positivo.")
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.chunk_size = chunk_size

    def _hash(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(self.chunk_size):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _validate_content(path: Path, extension: str) -> None:
        if extension == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, strict=True)
                header = next(reader, None)
                if header is None or len(header) < 2 or any(not item.strip() for item in header):
                    raise ValueError("El CSV necesita al menos dos encabezados no vacíos.")
                if next(reader, None) is None:
                    raise ValueError("El CSV no contiene filas de datos.")
        elif extension == ".json":
            with path.open("r", encoding="utf-8") as stream:
                json.load(stream)
        elif extension == ".jsonl":
            records = 0
            with path.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    if not line.strip():
                        continue
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError(f"La línea {line_number} debe contener un objeto JSON.")
                    records += 1
            if records == 0:
                raise ValueError("El JSONL no contiene registros.")
        elif extension in TEXT_EXTENSIONS:
            with path.open("r", encoding="utf-8") as stream:
                if not stream.read().strip():
                    raise ValueError("El archivo de texto está vacío.")
        elif extension in IMAGE_EXTENSIONS:
            try:
                from PIL import Image
            except ImportError as error:
                raise RuntimeError("Pillow es necesario para validar imágenes.") from error
            with Image.open(path) as image:
                image.verify()
        elif extension == ".onnx":
            # ONNX is recognized as a model artifact, never as a training dataset.
            if path.stat().st_size < 8:
                raise ValueError("El archivo ONNX es demasiado pequeño para ser un modelo válido.")
        else:
            raise ValueError("Formato no admitido por la inspección segura.")

    def inspect(self, source: str | Path) -> DataIntakeReport:
        original = Path(source).expanduser()
        if original.is_symlink():
            raise ValueError("No se admiten rutas simbólicas como origen de datos.")
        if not original.exists():
            raise FileNotFoundError(f"No existe el origen seleccionado: {original}")
        root = original.resolve(strict=True)
        if root.is_file():
            base = root.parent
            candidates = [(root, root.name)]
        elif root.is_dir():
            base = root
            candidates = []
            for current, directories, filenames in os.walk(root, followlinks=False):
                current_path = Path(current)
                directories[:] = sorted(
                    name for name in directories
                    if not (current_path / name).is_symlink()
                )
                for filename in sorted(filenames):
                    path = current_path / filename
                    if path.is_symlink() or not path.is_file():
                        continue
                    candidates.append((path, path.relative_to(base).as_posix()))
                    if len(candidates) > self.max_files:
                        raise ValueError(f"El origen supera el límite de {self.max_files} archivos.")
        else:
            raise ValueError("El origen debe ser un archivo o directorio regular.")

        if len(candidates) > self.max_files:
            raise ValueError(f"El origen supera el límite de {self.max_files} archivos.")

        reports: list[IntakeFile] = []
        total_bytes = 0
        for path, relative in candidates:
            try:
                size = path.stat().st_size
                total_bytes += size
                if size <= 0:
                    raise ValueError("Archivo vacío.")
                if size > self.max_file_bytes:
                    raise ValueError("El archivo supera el límite de tamaño individual.")
                if total_bytes > self.max_total_bytes:
                    raise ValueError("El origen supera el límite total de tamaño.")
                extension = path.suffix.lower()
                if extension not in SUPPORTED_EXTENSIONS:
                    raise ValueError("Extensión no admitida; no se ejecutará ni extraerá el archivo.")
                self._validate_content(path, extension)
                digest = self._hash(path)
                kind = (
                    "image" if extension in IMAGE_EXTENSIONS
                    else "text" if extension in TEXT_EXTENSIONS
                    else "tabular" if extension == ".csv"
                    else "chat_jsonl" if extension == ".jsonl"
                    else "onnx_model" if extension == ".onnx"
                    else "json"
                )
                reports.append(IntakeFile(relative, kind, size, digest, True))
            except (OSError, UnicodeError, ValueError, csv.Error, json.JSONDecodeError, RuntimeError) as error:
                try:
                    size = path.stat().st_size
                except OSError:
                    size = 0
                reports.append(IntakeFile(relative, "unsupported", size, None, False, str(error)))

        valid = [item for item in reports if item.valid]
        kinds = {item.format for item in valid}
        warnings: list[str] = []
        families: tuple[str, ...] = ()
        detected = "unknown"

        if valid and len(valid) == len(reports) and kinds == {"tabular"}:
            detected, families = "tabular_csv", ("ml",)
            warnings.append("El motor ML aún debe comprobar que las características sean numéricas y que exista una columna objetivo.")
        elif valid and len(valid) == len(reports) and kinds == {"chat_jsonl"}:
            detected, families = "chat_jsonl", ("llm",)
            warnings.append("El motor LLM debe validar el esquema conversacional, chat_template y máscaras de tokens assistant.")
        elif valid and len(valid) == len(reports) and kinds == {"image"}:
            detected = "image_files"
            if root.is_dir():
                class_counts: dict[str, int] = {}
                for item in valid:
                    parts = Path(item.relative_path).parts
                    if len(parts) >= 2:
                        class_counts[parts[0]] = class_counts.get(parts[0], 0) + 1
                if len(class_counts) >= 2 and all(count >= 2 for count in class_counts.values()):
                    detected, families = "image_folder", ("dl",)
                    warnings.append("El motor DL volverá a validar clases, muestras y recursos antes de entrenar.")
                else:
                    warnings.append("Las imágenes necesitan al menos dos carpetas de clase con muestras suficientes para ImageFolder.")
            else:
                warnings.append("Una imagen aislada no es un dataset etiquetado para entrenamiento DL.")
        elif valid and len(valid) == len(reports) and kinds == {"text"}:
            detected = "text_corpus"
            warnings.append("El texto requiere preparación y etiquetado; el motor LLM actual espera JSONL conversacional.")
        elif valid and len(valid) == len(reports) and kinds == {"onnx_model"}:
            detected = "onnx_model"
            warnings.append("ONNX se reconoce como artefacto de modelo para inspección/interoperabilidad, no como familia de entrenamiento.")
        elif valid and len(valid) == len(reports) and kinds == {"json"}:
            detected = "structured_json"
            warnings.append("El JSON requiere un adaptador de dataset específico antes de asignarlo a un motor.")
        elif valid:
            detected = "mixed_or_invalid"
            warnings.append("El conjunto mezcla formatos o contiene archivos rechazados; no se asignará automáticamente a un motor.")
        elif reports:
            detected = "unknown"
            warnings.append("No se encontró ningún archivo compatible; los archivos rechazados no se asignarán a un motor.")

        if not reports:
            warnings.append("No se encontraron archivos regulares en el origen seleccionado.")
        if any(not item.valid for item in reports):
            warnings.append("Hay archivos rechazados. Revisa los errores antes de preparar el dataset.")

        canonical = json.dumps(
            [
                {"path": item.relative_path, "size_bytes": item.size_bytes, "sha256": item.sha256, "valid": item.valid}
                for item in reports
            ],
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
        return DataIntakeReport(
            detected_format=detected,
            candidate_families=families,
            total_files=len(reports),
            valid_files=len(valid),
            rejected_files=len(reports) - len(valid),
            total_bytes=total_bytes,
            dataset_sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            files=tuple(reports),
            warnings=tuple(warnings),
        )
