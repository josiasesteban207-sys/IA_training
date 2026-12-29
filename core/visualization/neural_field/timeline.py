"""Append-only JSONL storage for snapshots captured from real model states."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Iterator
from .schema import NeuralFieldSnapshot


class SnapshotTimeline:
    def __init__(self, path: str | Path): self.path = Path(path)
    def append(self, snapshot: NeuralFieldSnapshot) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(snapshot.to_json() + "\n"); stream.flush()
    def read(self) -> Iterator[dict]:
        if not self.path.exists(): return
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip(): continue
                try: yield json.loads(line)
                except json.JSONDecodeError as error: raise ValueError(f"invalid timeline JSON at line {line_number}") from error
    def export_json(self, destination: str | Path) -> None:
        target = Path(destination); target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(list(self.read()), ensure_ascii=False, indent=2), encoding="utf-8")
