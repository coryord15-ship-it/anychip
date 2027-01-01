"""Register Phase 8 platform probe families with battery_scheduler."""
from __future__ import annotations

from platform_probes.common import FAMILIES, FAMILY_TITLES

FAKE_FAMILY_BASE_S = {
    "pcie_dma": 0.010,
    "nvme_usb4": 0.012,
    "power_transients": 0.008,
    "thermals": 0.006,
    "error_recovery": 0.009,
    "perf_per_watt": 0.005,
}

FAMILY_CELLS = {
    "pcie_dma": (
        ("link", 64, "sysfs"),
        ("h2d", 64, "pinned"),
        ("h2d", 64, "pageable"),
        ("d2h", 64, "pinned"),
        ("d2h", 64, "pageable"),
        ("latency", 64, "pinned"),
    ),
    "nvme_usb4": (
        ("nvme", 64, "read"),
        ("usb4", 64, "read"),
    ),
    "power_transients": (
        ("idle", 64, "hwmon"),
        ("ramp", 64, "hwmon"),
        ("peak", 64, "hwmon"),
    ),
    "thermals": (
        ("edge", 64, "hwmon"),
        ("junction", 64, "hwmon"),
        ("memory", 64, "hwmon"),
        ("throttle", 64, "clock"),
    ),
    "error_recovery": (
        ("hang", 64, "opt-in"),
        ("reset", 64, "recover"),
        ("memory", 64, "ras"),
    ),
    "perf_per_watt": (
        ("format", 64, "ratio"),
    ),
}


def platform_probe_cells():
    cells = []
    for family in FAMILIES:
        for fmt, size, layout in FAMILY_CELLS[family]:
            cell_id = f"platform/{family}/{fmt}/{size}/{layout}"
            cells.append({
                "id": cell_id,
                "format": fmt,
                "family": family,
                "size": int(size),
                "shape": f"{fmt}/{size}/{layout}",
                "layout": layout,
                "accumulator": "n/a",
                "pilot_size": int(size),
                "pilot_reps": 1,
                "full_reps": 3,
                "depth": "deep" if family in (
                    "power_transients", "error_recovery") else "shallow",
                "checkpoint": f"ckpt:platform:{family}",
                "kernel": f"kern:platform:{family}:{fmt}",
                "format_status": "platform_probe",
                "value_tags": ["platform_probe", family],
                "anomaly": False,
                "title": FAMILY_TITLES[family],
            })
    return cells


def _scheduler_modules():
    import sys
    seen = []
    for name in ("battery_scheduler", "__main__"):
        mod = sys.modules.get(name)
        if mod is None or not hasattr(mod, "register_catalog"):
            continue
        if mod not in seen:
            seen.append(mod)
    if not seen:
        import battery_scheduler as bs
        seen.append(bs)
    return seen


def register_with_scheduler():
    for bs in _scheduler_modules():
        bs.register_catalog(
            "platform-probes",
            platform_probe_cells,
            family_base_s=FAKE_FAMILY_BASE_S,
        )
    return list(FAMILIES)
