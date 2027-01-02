"""Probe which dtypes actually run on the selected torch device."""
from __future__ import annotations

from live_battery.runner import TorchLiveRunner, import_torch


def probe_device_census(runner=None, formats=None):
    """Return a census built from live probes, not other chips' profiles."""
    runner = runner or TorchLiveRunner(torch_mod=import_torch())
    formats = list(formats or [])
    out = {}
    for fmt in formats:
        path, reason = runner.path_for(fmt)
        status = {
            "native": "native",
            "emulated": "emulated",
            "unsupported": "needs-emulation",
            "needs-emulation": "needs-emulation",
            "wall": "wall",
            "not-applicable": "not-applicable",
        }.get(path, path)
        out[fmt] = {
            "run_path": path if path in (
                "native", "built", "emulated", "needs-emulation",
                "not-applicable") else "needs-emulation",
            "probe_path": path,
            "reason": reason,
            "census_source": "selected-device-probe",
            "profile_status": status,
        }
        if path in ("unsupported", "needs-emulation"):
            out[fmt]["needs_emulation"] = True
            out[fmt]["reason"] = reason or "no native path and no verified emulation yet"
        if path == "not-applicable":
            out[fmt]["reason"] = reason
    return {
        "formats": out,
        "profile_sources": ["selected-device-probe"],
        "device_name": runner.device_name,
        "gfx_id": runner.gfx_id,
        "ready": runner.ready,
        "ready_reason": runner.ready_reason,
    }
