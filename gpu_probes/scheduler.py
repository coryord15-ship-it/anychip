"""Register Phase 6 GPU probe families with battery_scheduler."""
from __future__ import annotations

from gpu_probes.common import FAMILIES, FAMILY_TITLES

# Dry-run timing table entries: fake seconds, not measurements.
FAKE_FAMILY_BASE_S = {
    "graphics_pipeline": 0.012,
    "frame_time": 0.020,
    "ray_tracing": 0.016,
    "video_codec": 0.010,
    "fp64_math": 0.008,
    "memory_model": 0.014,
}

# Cells the scheduler orders. Sizes are probe-specific, not GEMM cubes.
# Scheduler sizes stay in the same band as the AI catalog so dry-run
# ETAs are usable. Live probe dimensions live in gpu_probes/LIVE.md.
FAMILY_CELLS = {
    "graphics_pipeline": (
        ("raster", 64, "rgba8"),
        ("shader", 64, "rgba8"),
        ("texture_filter", 64, "linear"),
        ("compiler_quality", 64, "stats"),
    ),
    "frame_time": (
        ("steady", 64, "present"),
        ("shader_compile", 64, "present"),
        ("paging", 64, "present"),
        ("clock_change", 64, "present"),
    ),
    "ray_tracing": (
        ("primary", 64, "scene"),
        ("shadow", 64, "scene"),
        ("reflection", 64, "scene"),
        ("path", 64, "scene"),
    ),
    "video_codec": (
        ("h264", 64, "decode"),
        ("h264", 64, "encode"),
        ("hevc", 64, "decode"),
        ("hevc", 64, "encode"),
        ("av1", 64, "decode"),
        ("av1", 64, "encode"),
    ),
    "fp64_math": (
        ("fma", 64, "throughput"),
        ("div", 64, "ulp"),
        ("sqrt", 64, "ulp"),
        ("sin", 64, "ulp"),
    ),
    "memory_model": (
        ("mp", 64, "litmus"),
        ("sb", 64, "litmus"),
        ("iriw", 64, "litmus"),
        ("atomic_add", 64, "coherence"),
    ),
}


def gpu_probe_cells():
    """Catalog cells for the six Phase 6 families.

    These cells are not part of the ~11,000-cell format grid. The
    scheduler orders them when catalog='gpu-probes' or --gpu-probes.
    """
    cells = []
    for family in FAMILIES:
        for fmt, size, layout in FAMILY_CELLS[family]:
            cell_id = f"gpu/{family}/{fmt}/{size}/{layout}"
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
                    "frame_time", "memory_model") else "shallow",
                "checkpoint": f"ckpt:gpu:{family}",
                "kernel": f"kern:gpu:{family}:{fmt}",
                "format_status": "gpu_probe",
                "value_tags": ["gpu_probe", family],
                "anomaly": False,
                "title": FAMILY_TITLES[family],
            })
    return cells


def _scheduler_modules():
    """Yield loaded scheduler modules, including __main__ when the
    scheduler is launched as a script (python3 battery_scheduler.py).
    """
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
            "gpu-probes",
            gpu_probe_cells,
            family_base_s=FAKE_FAMILY_BASE_S,
        )
    return list(FAMILIES)
