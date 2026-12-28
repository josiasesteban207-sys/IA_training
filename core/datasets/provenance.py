"""Local dataset fingerprinting without copying or uploading dataset content."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import Any


def _hash_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_dataset_manifest(root: str | Path, *, include_hashes: bool = True) -> dict[str, Any]:
    """Create a deterministic manifest using root-relative paths only.

    Symlinks are skipped to prevent a manifest from silently traversing outside
    the selected dataset directory. File contents are hashed locally and never
    copied or transmitted.
    """
    base = Path(root).expanduser().resolve(strict=True)
    if not base.is_dir():
        raise NotADirectoryError(f"No es un directorio de dataset: {base}")
    entries = []
    for current, dirs, names in os.walk(base, followlinks=False):
        current_path = Path(current)
        dirs[:] = sorted(name for name in dirs if not (current_path / name).is_symlink())
        for name in sorted(names):
            path = current_path / name
            if path.is_symlink() or not path.is_file():
                continue
            stat = path.stat()
            item = {
                "path": path.relative_to(base).as_posix(),
                "size_bytes": int(stat.st_size),
            }
            if include_hashes:
                item["sha256"] = _hash_file(path)
            entries.append(item)
    entries.sort(key=lambda item: item["path"])
    canonical = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "schema_version": 1,
        "dataset_id": sha256(canonical.encode("utf-8")).hexdigest(),
        "file_count": len(entries),
        "total_bytes": sum(item["size_bytes"] for item in entries),
        "hashes_included": bool(include_hashes),
        "entries": entries,
    }


def save_dataset_manifest(manifest: dict[str, Any], destination: str | Path, *, overwrite: bool = False) -> Path:
    """Persist a manifest atomically; never replace an existing file by default."""
    target = Path(destination).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        raise FileExistsError(f"El manifiesto ya existe: {target}")
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    fd, temporary_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if target.exists() and not overwrite:
            raise FileExistsError(f"El manifiesto ya existe: {target}")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target.resolve()
