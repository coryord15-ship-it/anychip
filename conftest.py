"""Repo-root pytest configuration.

Tests marked ``@pytest.mark.gpu`` need a real AMD GPU / ROCm device.
On a CPU-only machine they are skipped with a clear reason -- never
faked as passing.
"""
import os

import pytest


def _has_rocm_device():
    if not os.path.exists("/dev/kfd"):
        return False
    try:
        return any(name.startswith("card") for name in os.listdir("/dev/dri"))
    except OSError:
        return False


def pytest_collection_modifyitems(config, items):
    if _has_rocm_device():
        return
    skip_gpu = pytest.mark.skip(
        reason="requires an AMD GPU / ROCm device (none present on this machine)"
    )
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
