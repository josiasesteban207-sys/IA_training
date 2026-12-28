"""Validate held-out LLM benchmark JSONL without retaining its text."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def inspect_benchmark_jsonl(
    path: str | Path, *, max_records: int | None = None
) -> dict[str, Any]:
    """Validate {"prompt": ..., "reference": ...} records without returning text.

    Optional IDs must be unique. The report contains only structural metadata,
    never prompts, references, or absolute file paths.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"No existe el benchmark: {source}")
    if max_records is not None and (
        isinstance(max_records, bool) or not isinstance(max_records, int) or max_records < 1
    ):
        raise ValueError("max_records debe ser un entero positivo.")

    record_count = 0
    total_bytes = 0
    truncated = False
    seen_ids: set[str] = set()
    with source.open("rb") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            total_bytes += len(raw_line)
            if not raw_line.strip():
                continue
            if max_records is not None and record_count >= max_records:
                truncated = True
                break
            try:
                record = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"JSONL inválido en la línea {line_number}.") from exc
            if not isinstance(record, dict):
                raise ValueError(f"La línea {line_number} debe contener un objeto JSON.")
            prompt, reference = record.get("prompt"), record.get("reference")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"prompt vacío o no textual en la línea {line_number}.")
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"reference vacío o no textual en la línea {line_number}.")
            case_id = record.get("id")
            if case_id is not None:
                if not isinstance(case_id, str) or not case_id.strip():
                    raise ValueError(f"id inválido en la línea {line_number}.")
                if case_id in seen_ids:
                    raise ValueError(f"id duplicado en la línea {line_number}.")
                seen_ids.add(case_id)
            record_count += 1

    if record_count == 0:
        raise ValueError("El benchmark no contiene casos válidos.")
    return {
        "record_count": record_count,
        "bytes_scanned": total_bytes,
        "truncated_scan": truncated,
        "content_retained": False,
        "absolute_path_retained": False,
        "schema": "prompt_reference_jsonl_v1",
    }
