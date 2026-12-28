from pathlib import Path
import pytest
from core.storage.manager import StorageManager


def test_initialize_creates_expected_layout(tmp_path: Path):
    manager = StorageManager(tmp_path, reserve_bytes=0)
    created = manager.initialize()
    assert (tmp_path / "datasets").is_dir()
    assert (tmp_path / "models" / "llm").is_dir()
    assert len(created) == len(manager.DIRECTORIES)


def test_missing_drive_is_reported(tmp_path: Path):
    manager = StorageManager(tmp_path / "disconnected", reserve_bytes=0)
    assert not manager.inspect().exists
    with pytest.raises(FileNotFoundError):
        manager.require_capacity(1)


def test_capacity_respects_reserved_space(tmp_path: Path):
    manager = StorageManager(tmp_path, reserve_bytes=10**30)
    with pytest.raises(OSError, match="Espacio insuficiente"):
        manager.require_capacity(1)


def test_path_for_prevents_traversal(tmp_path: Path):
    manager = StorageManager(tmp_path, reserve_bytes=0)
    with pytest.raises(ValueError, match="sale del directorio"):
        manager.path_for("datasets", "..", "..", "outside.txt")
