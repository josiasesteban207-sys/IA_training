"""Runtime capability detection and execution planning for AI_TRAINER."""

from core.runtime.device import DeviceInfo, detect_device, inspect_hardware

__all__ = ["DeviceInfo", "detect_device", "inspect_hardware"]

from core.runtime.execution import ExecutionTarget, RemoteExecutor, RemoteJob, ResourceLimits

__all__ += ["ExecutionTarget", "RemoteExecutor", "RemoteJob", "ResourceLimits"]

from core.runtime.reproducibility import apply_reproducibility, environment_fingerprint

__all__ += ["apply_reproducibility", "environment_fingerprint"]
