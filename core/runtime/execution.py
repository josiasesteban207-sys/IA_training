"""Provider-neutral contracts for local and remote training execution.

Remote implementations must be explicit, authenticated adapters. This module
intentionally contains no provider credentials, network client, or implicit upload.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


ExecutionMode = Literal["local", "remote"]


@dataclass(frozen=True)
class ResourceLimits:
    max_runtime_seconds: int | None = None
    max_memory_mb: int | None = None
    max_gpu_count: int = 1
    max_storage_mb: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_runtime_seconds", "max_memory_mb", "max_storage_mb"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} debe ser mayor que cero.")
        if self.max_gpu_count < 0:
            raise ValueError("max_gpu_count no puede ser negativo.")


@dataclass(frozen=True)
class ExecutionTarget:
    mode: ExecutionMode = "local"
    device: str = "auto"
    limits: ResourceLimits = ResourceLimits()
    remote_profile: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"local", "remote"}:
            raise ValueError("mode debe ser local o remote.")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device debe ser auto, cpu, cuda o mps.")
        if self.mode == "remote" and not self.remote_profile:
            raise ValueError("La ejecución remota requiere un remote_profile configurado.")
        if self.mode == "local" and self.remote_profile is not None:
            raise ValueError("remote_profile solo se usa con ejecución remota.")


@dataclass(frozen=True)
class RemoteJob:
    job_id: str
    state: str
    logs_uri: str | None = None


class RemoteExecutor(Protocol):
    """Contract implemented by an explicitly configured remote runner."""

    def submit(self, specification: dict[str, object]) -> RemoteJob:
        """Submit a validated job; implementations must enforce resource limits."""
        ...

    def status(self, job_id: str) -> RemoteJob:
        """Return the current state of a previously submitted job."""
        ...

    def cancel(self, job_id: str) -> bool:
        """Request cancellation and report whether it was accepted."""
        ...

    def fetch_artifacts(self, job_id: str, destination: str) -> list[str]:
        """Download only artifacts belonging to the requested job."""
        ...
