"""Streaming dataset profiler with bounded memory and explicit validation."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except ImportError:  # Optional at runtime; image validation becomes conservative.
    Image = None


@dataclass
class DatasetProfile:
    ruta: str
    tipo: str
    total_archivos: int
    archivos_validos: int
    archivos_corruptos: int
    duplicados: int
    clases: dict[str, int]
    extensiones: dict[str, int]
    tamano_bytes: int
    tipo_dispositivo: str = "unknown"
    fabricante: str = "Desconocido"
    modelo_equipo: str = "Desconocido"
    tiene_bateria: bool = False
    bateria_porcentaje: float | None = None
    conectado_corriente: bool | None = None


class DatasetProfiler:
    EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, device_detector: Any | None = None, chunk_size: int = 1024 * 1024):
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size debe ser un entero positivo.")
        self.device_detector = device_detector
        self.chunk_size = chunk_size

    def _device_metadata(self) -> dict[str, Any]:
        if self.device_detector is None:
            try:
                from core.device_type_detector import DeviceTypeDetector
                detector = DeviceTypeDetector()
            except ImportError:
                return {}
        else:
            detector = self.device_detector
        try:
            info = detector.detectar()
            return {
                "tipo_dispositivo": getattr(info, "tipo", "unknown"),
                "fabricante": getattr(info, "fabricante", "Desconocido"),
                "modelo_equipo": getattr(info, "modelo", "Desconocido"),
                "tiene_bateria": bool(getattr(info, "tiene_bateria", False)),
                "bateria_porcentaje": getattr(info, "bateria_porcentaje", None),
                "conectado_corriente": getattr(info, "conectado_corriente", None),
            }
        except Exception:
            # Dataset profiling must not fail because optional host metadata is unavailable.
            return {}

    def _validate_file(self, path: Path, extension: str) -> tuple[str, int]:
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            while True:
                block = stream.read(self.chunk_size)
                if not block:
                    break
                size += len(block)
                digest.update(block)
        if size == 0:
            raise ValueError("empty file")

        if extension in self.EXTENSIONES_IMAGEN and Image is not None:
            with Image.open(path) as image:
                image.verify()
        elif extension == ".json":
            with path.open("r", encoding="utf-8") as stream:
                json.load(stream)
        elif extension == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                for _ in csv.reader(stream, strict=True):
                    pass
        return digest.hexdigest(), size

    def analizar(self, ruta: str | Path) -> DatasetProfile:
        root = Path(ruta).expanduser()
        if not root.exists():
            raise FileNotFoundError(f"Dataset no encontrado: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"La ruta del dataset no es un directorio: {root}")

        files = sorted(
            (item for item in root.rglob("*") if item.is_file() and not item.is_symlink()),
            key=lambda item: item.as_posix().casefold(),
        )
        extensions: Counter[str] = Counter()
        classes: Counter[str] = Counter()
        seen_hashes: set[str] = set()
        valid = corrupt = duplicates = total_size = 0
        detected_types: set[str] = set()

        for path in files:
            extension = path.suffix.lower()
            extensions[extension] += 1
            try:
                digest, size = self._validate_file(path, extension)
            except (OSError, UnicodeError, ValueError, csv.Error, json.JSONDecodeError):
                corrupt += 1
                continue

            valid += 1
            total_size += size
            if digest in seen_hashes:
                duplicates += 1
            else:
                seen_hashes.add(digest)

            if extension in self.EXTENSIONES_IMAGEN:
                detected_types.add("image")
                relative_parent = path.parent.relative_to(root)
                if relative_parent.parts:
                    classes[relative_parent.parts[0]] += 1
            elif extension == ".csv":
                detected_types.add("tabular")
            elif extension == ".json":
                detected_types.add("json")

        if "image" in detected_types:
            dataset_type = "image"
        elif "tabular" in detected_types:
            dataset_type = "tabular"
        elif "json" in detected_types:
            dataset_type = "json"
        else:
            dataset_type = "unknown"

        metadata = {
            "tipo_dispositivo": "unknown",
            "fabricante": "Desconocido",
            "modelo_equipo": "Desconocido",
            "tiene_bateria": False,
            "bateria_porcentaje": None,
            "conectado_corriente": None,
        }
        metadata.update(self._device_metadata())

        return DatasetProfile(
            ruta=str(root.resolve()),
            tipo=dataset_type,
            total_archivos=len(files),
            archivos_validos=valid,
            archivos_corruptos=corrupt,
            duplicados=duplicates,
            clases=dict(classes),
            extensiones=dict(extensions),
            tamano_bytes=total_size,
            **metadata,
        )
