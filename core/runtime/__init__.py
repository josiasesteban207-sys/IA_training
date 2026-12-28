"""Runtime capability detection and execution planning for AI_TRAINER."""

from core.runtime.device import DeviceInfo, detect_device, inspect_hardware

__all__ = ["DeviceInfo", "detect_device", "inspect_hardware"]

from core.runtime.execution import ExecutionTarget, RemoteExecutor, RemoteJob, ResourceLimits

__all__ += ["ExecutionTarget", "RemoteExecutor", "RemoteJob", "ResourceLimits"]
