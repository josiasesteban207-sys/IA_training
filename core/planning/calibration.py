"""Append-only local performance history for comparable training runs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import statistics
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CalibrationSignature:
    family: str
    architecture: str
    device: str
    precision: str
    image_size: int
    batch_size: int
    num_workers: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationRecord:
    signature: CalibrationSignature
    experiment_id: str
    steps: int
    elapsed_seconds: float
    steps_per_second: float
    peak_vram_bytes: int | None
    recorded_at: str

    @classmethod
    def create(cls, signature, experiment_id, steps, elapsed_seconds, peak_vram_bytes=None):
        if not experiment_id.strip():
            raise ValueError("experiment_id no puede estar vacío.")
        if steps <= 0 or elapsed_seconds <= 0:
            raise ValueError("steps y elapsed_seconds deben ser positivos.")
        if peak_vram_bytes is not None and peak_vram_bytes < 0:
            raise ValueError("peak_vram_bytes no puede ser negativo.")
        return cls(
            signature=signature,
            experiment_id=experiment_id,
            steps=steps,
            elapsed_seconds=float(elapsed_seconds),
            steps_per_second=steps / float(elapsed_seconds),
            peak_vram_bytes=peak_vram_bytes,
            recorded_at=datetime.now(timezone.utc).isoformat(),
        )


class CalibrationStore:
    """Stores minimal performance metadata, never dataset paths or contents."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()

    def append(self, record: CalibrationRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(asdict(record), ensure_ascii=False, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(payload + "\n")
            stream.flush()

    def matching_records(self, signature: CalibrationSignature) -> list[CalibrationRecord]:
        if not self.path.is_file():
            return []
        matches = []
        expected = signature.to_dict()
        with self.path.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    item: dict[str, Any] = json.loads(line)
                    if item.get("signature") != expected:
                        continue
                    record = CalibrationRecord(
                        signature=signature,
                        experiment_id=str(item["experiment_id"]),
                        steps=int(item["steps"]),
                        elapsed_seconds=float(item["elapsed_seconds"]),
                        steps_per_second=float(item["steps_per_second"]),
                        peak_vram_bytes=None if item.get("peak_vram_bytes") is None else int(item["peak_vram_bytes"]),
                        recorded_at=str(item["recorded_at"]),
                    )
                    if record.steps > 0 and record.elapsed_seconds > 0 and record.steps_per_second > 0:
                        matches.append(record)
                except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                    continue
        return matches

    def median_throughput(self, signature: CalibrationSignature, minimum_samples: int = 3):
        if minimum_samples <= 0:
            raise ValueError("minimum_samples debe ser positivo.")
        records = self.matching_records(signature)
        if len(records) < minimum_samples:
            return None, len(records)
        recent = records[-10:]
        return statistics.median(item.steps_per_second for item in recent), len(records)
