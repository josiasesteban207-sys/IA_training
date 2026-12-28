"""Non-destructive storage management for local AI_TRAINER artifacts.

The manager inspects capacity and creates an explicit directory layout. It never
removes user files and never assumes an external drive stays connected.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import shutil


@dataclass(frozen=True)
class StorageSnapshot:
    path: str
    exists: bool
    total_bytes: int
    used_bytes: int
    free_bytes: int

    @property
    def free_gb(self) -> float:
        return self.free_bytes / (1024 ** 3)

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["free_gb"] = round(self.free_gb, 3)
        return result


class StorageManager:
    """Inspect a chosen storage root and manage AI_TRAINER folders safely."""

    DIRECTORIES = (
        "datasets", "models/ml", "models/dl", "models/llm",
        "checkpoints", "experiments", "telemetry", "reports", "archives",
    )

    def __init__(self, root: str | Path, reserve_bytes: int = 5 * 1024**3) -> None:
        if reserve_bytes < 0:
            raise ValueError("reserve_bytes no puede ser negativo.")
        self.root = Path(root).expanduser().resolve()
        self.reserve_bytes = reserve_bytes

    def inspect(self) -> StorageSnapshot:
        if not self.root.exists() or not self.root.is_dir():
            return StorageSnapshot(str(self.root), False, 0, 0, 0)
        usage = shutil.disk_usage(self.root)
        return StorageSnapshot(
            path=str(self.root), exists=True, total_bytes=usage.total,
            used_bytes=usage.used, free_bytes=usage.free,
        )

    def initialize(self) -> list[Path]:
        """Create the standard layout, without deleting or moving existing files."""
        if not self.root.exists():
            raise FileNotFoundError(f"La unidad o ruta no está disponible: {self.root}")
        if not self.root.is_dir():
            raise NotADirectoryError(str(self.root))
        created = []
        for relative in self.DIRECTORIES:
            target = self.root / relative
            target.mkdir(parents=True, exist_ok=True)
            created.append(target)
        return created

    def require_capacity(self, required_bytes: int) -> StorageSnapshot:
        if required_bytes < 0:
            raise ValueError("required_bytes no puede ser negativo.")
        snapshot = self.inspect()
        if not snapshot.exists:
            raise FileNotFoundError(f"La unidad o ruta no está disponible: {self.root}")
        available = max(0, snapshot.free_bytes - self.reserve_bytes)
        if required_bytes > available:
            raise OSError(
                "Espacio insuficiente: se requieren "
                f"{required_bytes / (1024**3):.2f} GiB y solo hay "
                f"{available / (1024**3):.2f} GiB utilizables, "
                f"manteniendo una reserva de {self.reserve_bytes / (1024**3):.2f} GiB."
            )
        return snapshot

    def path_for(self, category: str, *parts: str) -> Path:
        allowed = {item.split("/")[0] for item in self.DIRECTORIES}
        if category not in allowed:
            raise ValueError(f"Categoría de almacenamiento no permitida: {category}")
        candidate = (self.root / category).joinpath(*parts).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError("La ruta solicitada sale del directorio de almacenamiento.")
        return candidate
