"""Register Phase 13 dtype-matrix families with battery_scheduler."""
from __future__ import annotations

import dtype_registry

from dtype_matrix.applicability import family_applies
from dtype_matrix.families import (
    CACHE_LAYOUTS,
    DEEP_FAMILIES,
    FAKE_FAMILY_BASE_S,
    FAMILIES,
    FAMILY_TITLES,
    KV_LAYOUTS,
    ROUND_LAYOUTS,
    SCALE_LAYOUTS,
    WAVE_LAYOUTS,
)
from dtype_matrix.isa import family_isa_decision

PILOT_SIZE = 64
FULL_REPS = 3


def _layouts_for(family):
    if family == "kv_cache_dtype":
        return KV_LAYOUTS
    if family == "wave_wmma_swmmac":
        return WAVE_LAYOUTS
    if family == "scale_factor_storage":
        return SCALE_LAYOUTS
    if family == "cache_hints":
        return CACHE_LAYOUTS
    if family == "rounding_mode_matrix":
        return ROUND_LAYOUTS
    return ("default",)


def _cell(fmt, family, layout, *, format_status=None, mode=None, note=None,
          arch=None):
    deep = family in DEEP_FAMILIES
    decision = family_isa_decision(arch, family, fmt) if arch else {}
    return {
        "id": f"dtype/{family}/{fmt}/{layout}",
        "format": fmt,
        "family": family,
        "size": PILOT_SIZE,
        "shape": f"{fmt}/{layout}",
        "layout": layout,
        "accumulator": "fp32",
        "pilot_size": PILOT_SIZE,
        "pilot_reps": 1,
        "full_reps": FULL_REPS,
        "depth": "deep" if deep else "shallow",
        "checkpoint": f"ckpt:dtype:{fmt}",
        "kernel": f"kern:dtype:{family}:{fmt}",
        "format_status": format_status,
        "value_tags": ["dtype_matrix", family],
        "anomaly": False,
        "axis": "dtype_matrix",
        "mode": mode,
        "adaptation_note": note,
        "title": FAMILY_TITLES[family],
        "verification": "UNVERIFIED",
        "run_path": decision.get("run_path"),
        "wall_reason": decision.get("wall_reason"),
        "isa_wall": decision.get("isa_wall"),
        "fixpack": decision.get("fixpack"),
    }


def dtype_matrix_cells(*, registry=None, formats=None, arch=None, families=None):
    registry = registry or dtype_registry.load_registry()
    wanted = set(formats) if formats else None
    families = tuple(families) if families else FAMILIES
    cells = []
    for family in families:
        layouts = _layouts_for(family)
        for entry in registry["types"]:
            fmt = entry["name"]
            if wanted is not None and fmt not in wanted:
                continue
            mode, note = family_applies(family, entry)
            if not mode:
                continue
            for layout in layouts:
                cells.append(_cell(
                    fmt, family, layout,
                    format_status=entry.get("status"),
                    mode=mode, note=note, arch=arch))
    return cells


def cell_counts(*, registry=None, arch=None):
    registry = registry or dtype_registry.load_registry()
    cells = dtype_matrix_cells(registry=registry, arch=arch)
    per_family = {}
    per_dtype = {}
    per_family_dtype = {}
    for cell in cells:
        family = cell["family"]
        fmt = cell["format"]
        per_family[family] = per_family.get(family, 0) + 1
        per_dtype[fmt] = per_dtype.get(fmt, 0) + 1
        per_family_dtype.setdefault(family, {})
        per_family_dtype[family][fmt] = per_family_dtype[family].get(fmt, 0) + 1
    n_before = len(registry["types"]) * len(FAMILIES)
    return {
        "n_types": len(registry["types"]),
        "n_families": len(FAMILIES),
        "n_cells": len(cells),
        "n_unfiltered_family_x_type": n_before,
        "cells_removed_by_filter": None,
        "per_family": per_family,
        "per_dtype": per_dtype,
        "per_family_dtype": per_family_dtype,
        "verification": "UNVERIFIED",
    }


def filter_report(*, registry=None):
    registry = registry or dtype_registry.load_registry()
    rows = []
    kept = 0
    removed = 0
    for family in FAMILIES:
        applicable = []
        skipped = []
        for entry in registry["types"]:
            mode, _note = family_applies(family, entry)
            if mode:
                applicable.append(entry["name"])
            else:
                skipped.append(entry["name"])
        layouts = len(_layouts_for(family))
        kept += len(applicable) * layouts
        removed += len(skipped) * layouts
        rows.append({
            "family": family,
            "n_applicable_types": len(applicable),
            "n_skipped_types": len(skipped),
            "layouts": layouts,
            "n_cells": len(applicable) * layouts,
            "skipped_types": skipped,
        })
    return {
        "n_types": len(registry["types"]),
        "n_families": len(FAMILIES),
        "cells_kept": kept,
        "cells_removed": removed,
        "families": rows,
    }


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
            "dtype-matrix",
            dtype_matrix_cells,
            family_base_s=FAKE_FAMILY_BASE_S,
        )
    return list(FAMILIES)
