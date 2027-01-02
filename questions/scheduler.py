"""Question axis for battery_scheduler, plus the GEMM applicability filter."""
from __future__ import annotations

import dtype_registry

from questions.catalog import load_catalog
from questions.expand import expand_all, expand_format
from questions.rules import device_accepts_format, is_gemm_type

QUESTION_FAMILIES_FAKE_S = {
    "FMT": 0.002,
    "SCALE": 0.003,
    "ACCUM": 0.003,
    "EDGE": 0.002,
    "LAYOUT": 0.003,
    "STATE": 0.003,
    "ENV": 0.004,
    "ERR": 0.002,
    "INPUT": 0.002,
    "SPARSE": 0.003,
    "CALIB": 0.003,
    "MIXED": 0.004,
    "CONV": 0.003,
    "ATTN": 0.004,
    "MOE": 0.004,
    "MODEL": 0.005,
    "TRAIN": 0.005,
    "SERVE": 0.005,
    "LANE": 0.003,
    "DETERM": 0.003,
    "EMUL": 0.003,
    "MULTI": 0.004,
}

DEEP_TAGS = frozenset({"ROLE", "HOME"})
PILOT_SIZE = 64
FULL_REPS = 5
DEEP_SIZE = 2048


def gemm_filter_report(registry=None):
    """How many planned GEMM cells the non-GEMM filter removes."""
    registry = registry or dtype_registry.load_registry()
    families = 7
    sizes = 4
    layouts = 4
    per_type = families * sizes * layouts
    kept = []
    removed = []
    for entry in registry["types"]:
        if is_gemm_type(entry):
            kept.append(entry["name"])
        else:
            removed.append(entry["name"])
    n_before = len(registry["types"]) * per_type
    n_removed = len(removed) * per_type
    import battery_scheduler
    n_after = len(battery_scheduler.planned_catalog(registry=registry))
    return {
        "n_types": len(registry["types"]),
        "n_gemm_types": len(kept),
        "n_nongemm_types": len(removed),
        "nongemm_types": removed,
        "cells_before": n_before,
        "cells_removed": n_removed,
        "cells_after": n_after,
        "per_type_cells": per_type,
    }


def _question_cell(fmt, item, *, format_status=None):
    deep = item.get("tag") in DEEP_TAGS
    size = DEEP_SIZE if deep else PILOT_SIZE
    family = item["family"]
    qid = item["id"]
    return {
        "id": f"{fmt}/q{qid}",
        "format": fmt,
        "family": family,
        "question_id": qid,
        "tag": item.get("tag"),
        "mode": item.get("mode"),
        "size": size,
        "shape": f"q{qid}",
        "layout": "Q",
        "accumulator": "fp32",
        "pilot_size": PILOT_SIZE,
        "pilot_reps": 1,
        "full_reps": FULL_REPS,
        "depth": "deep" if deep else "shallow",
        "checkpoint": f"ckpt:{fmt}",
        "kernel": f"kern:{fmt}:q:{family}",
        "format_status": format_status,
        "value_tags": [item.get("tag") or "CORE"],
        "anomaly": False,
        "axis": "question",
        "verification": "UNVERIFIED",
    }


def question_cells(*, catalog=None, registry=None, formats=None, device=None):
    catalog = catalog or load_catalog()
    registry = registry or dtype_registry.load_registry()
    expansion = expand_all(
        catalog=catalog, registry=registry, device=device, formats=formats)
    status_by_name = {e["name"]: e.get("status") for e in registry["types"]}
    cells = []
    for fmt, payload in expansion["sets"].items():
        for item in payload["questions"]:
            cells.append(_question_cell(
                fmt, item, format_status=status_by_name.get(fmt)))
    return cells


def question_axis_plan(*, catalog=None, registry=None, device=None,
                       formats=None):
    catalog = catalog or load_catalog()
    registry = registry or dtype_registry.load_registry()
    expansion = expand_all(
        catalog=catalog, registry=registry, device=device, formats=formats)
    cells = question_cells(
        catalog=catalog, registry=registry, formats=formats, device=device)
    filt = gemm_filter_report(registry)
    return {
        "axis": "question",
        "source": catalog["source"],
        "label": catalog.get("label"),
        "n_cells": len(cells),
        "per_format": expansion["per_format"],
        "n_instances": expansion["n_instances"],
        "gemm_filter": filt,
        "verification": "UNVERIFIED",
        "cells": cells,
        "catalog_n": catalog["n"],
        "tag_counts": catalog["tag_counts"],
    }


def cells_for_device(device, *, catalog=None, registry=None):
    registry = registry or dtype_registry.load_registry()
    formats = [
        entry["name"] for entry in registry["types"]
        if device_accepts_format(device, entry)
    ]
    return question_cells(
        catalog=catalog, registry=registry, formats=formats, device=device)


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
            "questions",
            question_cells,
            family_base_s=QUESTION_FAMILIES_FAKE_S,
        )
    return True
