import pytest

from core.runtime.execution import ExecutionTarget, ResourceLimits


def test_local_execution_is_the_safe_default():
    target = ExecutionTarget()
    assert target.mode == "local"
    assert target.device == "auto"
    assert target.remote_profile is None


def test_remote_execution_requires_an_explicit_profile():
    with pytest.raises(ValueError, match="remote_profile"):
        ExecutionTarget(mode="remote")


def test_remote_execution_can_name_a_configured_profile():
    target = ExecutionTarget(mode="remote", remote_profile="lab-gpu")
    assert target.mode == "remote"
    assert target.remote_profile == "lab-gpu"


def test_resource_limits_reject_invalid_values():
    with pytest.raises(ValueError):
        ResourceLimits(max_runtime_seconds=0)
    with pytest.raises(ValueError):
        ResourceLimits(max_gpu_count=-1)
