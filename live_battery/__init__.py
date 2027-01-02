"""Live GEMM cell harness for the staged battery.

Torch is optional and imported lazily. Missing torch or a missing
GPU device records a wall; timings are never faked.
"""
from live_battery.census import probe_device_census
from live_battery.device import pin_selected_device, resolve_run_device
from live_battery.hygiene import (
    SIZE_CAP_BYTES,
    compact_run_summary,
    redact_obj,
    write_submission_artifacts,
)
from live_battery.runner import TorchLiveRunner, summarize_reps, throughput
from live_battery.sampler import PowerSampler

__all__ = [
    "PowerSampler",
    "SIZE_CAP_BYTES",
    "TorchLiveRunner",
    "compact_run_summary",
    "pin_selected_device",
    "probe_device_census",
    "redact_obj",
    "resolve_run_device",
    "summarize_reps",
    "throughput",
    "write_submission_artifacts",
]
