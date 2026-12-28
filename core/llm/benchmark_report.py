"""Atomic persistence for sanitized LLM benchmark reports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping


def save_benchmark_report(
    report: Mapping[str, Any],
    destination: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a caller-sanitized JSON report atomically.

    This function validates JSON serializability, not privacy. Callers must omit
    prompts, references, generated text, credentials, and sensitive metadata.
    Existing reports are preserved unless overwrite=True is explicitly set.
    """
    if not isinstance(report, Mapping):
        raise TypeError("report debe ser un mapping.")
    target = Path(destination).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        dict(report), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ) + "\n"

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, target)
        else:
            # Hard-link creation is atomic and fails rather than replacing a file.
            os.link(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target.resolve()
