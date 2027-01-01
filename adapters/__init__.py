"""Vendor adapter layer: one way to talk to any chip.

Adapters: rocm, vulkan, cpu, cuda, intel (stub), NPU stubs
(amdxdna, intel_vpu, apple_ane), and Metal. Fake adapters
load from a fixture so CI can run with no GPU.
"""
from __future__ import annotations

import os

from adapters.base import INTERFACE_METHODS, STATUSES, Adapter
from adapters.cpu import CpuAdapter
from adapters.cuda import CudaAdapter
from adapters.fake import FakeAdapter, adapters_from_fixture, default_fixture_path
from adapters.intel import IntelAdapter
from adapters.metal import MetalAdapter
from adapters.npu import (
    AmdXdnaAdapter,
    AppleAneAdapter,
    IntelVpuAdapter,
)
from adapters.rocm import RocmAdapter
from adapters.vulkan import VulkanAdapter

ADAPTER_ORDER = (
    "rocm", "vulkan", "cpu", "cuda", "intel",
    "amdxdna", "intel_vpu", "apple_ane", "metal",
)

_LIVE = {
    "rocm": RocmAdapter,
    "vulkan": VulkanAdapter,
    "cpu": CpuAdapter,
    "cuda": CudaAdapter,
    "intel": IntelAdapter,
    "amdxdna": AmdXdnaAdapter,
    "intel_vpu": IntelVpuAdapter,
    "apple_ane": AppleAneAdapter,
    "metal": MetalAdapter,
}


def live_adapters(names=None):
    names = tuple(names) if names else ADAPTER_ORDER
    out = []
    for name in names:
        cls = _LIVE.get(name)
        if cls is None:
            raise ValueError(f"unknown adapter {name!r}")
        out.append(cls())
    return out


def load_adapters(*, fixtures=None, names=None):
    path = fixtures or os.environ.get("ANYCHIP_ADAPTER_FIXTURES")
    if path:
        adapters = adapters_from_fixture(path)
        if names:
            wanted = set(names)
            adapters = [a for a in adapters if a.name in wanted]
        return adapters
    return live_adapters(names)


def detect_all(*, fixtures=None, names=None):
    """Enumerate every adapter. Returns a detect report dict."""
    adapters = load_adapters(fixtures=fixtures, names=names)
    report = {
        "adapters": [],
        "devices": [],
        "walls": [],
        "fixture": bool(fixtures or os.environ.get("ANYCHIP_ADAPTER_FIXTURES")),
    }
    for adapter in adapters:
        listing = adapter.enumerate_devices()
        entry = {
            "adapter": adapter.name,
            "vendor": adapter.vendor,
            "implemented": getattr(adapter, "implemented", True),
            "status": listing.get("status"),
            "devices": listing.get("devices") or [],
            "walls": listing.get("walls") or [],
            "evidence": listing.get("evidence"),
            "boundary": listing.get("boundary"),
        }
        if listing.get("recorded_lane"):
            entry["recorded_lane"] = listing["recorded_lane"]
        report["adapters"].append(entry)
        report["devices"].extend(entry["devices"])
        report["walls"].extend(entry["walls"])
    try:
        from trust.attribution import attach_detect_attribution
        attach_detect_attribution(report)
    except Exception as exc:
        report.setdefault("walls", []).append({
            "adapter": "attribution",
            "reason": f"attribution check unread: {exc}",
            "status": "wall",
        })
    return report


def gpu_devices(*, fixtures=None):
    report = detect_all(fixtures=fixtures)
    return [d for d in report["devices"] if d.get("kind") == "gpu"]


__all__ = [
    "ADAPTER_ORDER",
    "INTERFACE_METHODS",
    "STATUSES",
    "Adapter",
    "CpuAdapter",
    "CudaAdapter",
    "FakeAdapter",
    "AmdXdnaAdapter",
    "AppleAneAdapter",
    "IntelAdapter",
    "IntelVpuAdapter",
    "MetalAdapter",
    "RocmAdapter",
    "VulkanAdapter",
    "adapters_from_fixture",
    "default_fixture_path",
    "detect_all",
    "gpu_devices",
    "live_adapters",
    "load_adapters",
]
