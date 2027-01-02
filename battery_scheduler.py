#!/usr/bin/env python3
"""battery_scheduler.py - staged all-format battery runner.

Approved run order (the maintainer): a fresh out-of-the-box battery does
not walk the catalog in registry order. It runs in four stages so a
stopped run still leaves a usable map:

  Stage 0  validity and census
           measurement-validity first (clock/power state, thermals,
           timer resolution), then which path exists per format
           (native, built, or emulated). BLOCKED is not a status:
           every cell is assigned a run path, and a wall hit while
           running is recorded as a result.
  Stage 1  pilot
           every cell once at its smallest size and one rep. Complete
           shallow map, early crash/hang catch, timings for a
           per-probe-family cost model and a printed/saved ETA.
  Stage 2  full runs by value per unit time
           anomalies, DZ4/FP4 legs, and new substrate finds (INT4
           WMMA, SWMMAC) first; long-tail formats later. Cells that
           share an expensive setup are grouped; the grouping key is
           configurable and measured setup costs are recorded.
  Stage 3  slowest/deepest cells last
           so the run can stop at any time and still leave a complete
           (shallower at the tail) map.

Safeguards: a sentinel cell every N cells (N configurable) flags
drift; order within each group is a seeded shuffle; each finished
cell is written immediately with its boundary fields; resume skips
cells already on disk.

The conductor (conductor.py) still plans card bring-up. This module
is the battery that runs after that bring-up. Dry-run / simulated
mode uses fake cells and timings so the scheduler is testable on CPU.

Stdlib only. Usage:
  python3 battery_scheduler.py --dry-run --out /tmp/battery-dry
  python3 battery_scheduler.py --dry-run --catalog planned --plan-only
  python3 battery_scheduler.py --dry-run --catalog questions --plan-only
  python3 battery_scheduler.py --dry-run --catalog dtype-matrix --plan-only
  python3 battery_scheduler.py --dry-run --catalog ai-boxes --plan-only
  python3 battery_scheduler.py --resume --out /tmp/battery-dry
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone

import dtype_registry

HERE = os.path.dirname(os.path.abspath(__file__))

# Seven transferable question families from the approved battery
# organization (format x question). Conditions below put the planned
# catalog in the ~11,000-cell band named for the queued battery.
PROBE_FAMILIES = (
    "rank_flip_block_scale",
    "floor_ceiling_census",
    "scale_statistics",
    "accumulator_autopsy",
    "lane_schism",
    "pick_atlas",
    "role_grading",
)

DEFAULT_LAYOUTS = ("NN", "TN", "NT", "TT")
DEFAULT_SIZES = (64, 256, 1024, 2048)
PILOT_SIZE = 64
PILOT_REPS = 5
FULL_REPS = 5
DEEP_SIZE = 2048
DEEP_FAMILIES = ("pick_atlas", "accumulator_autopsy", "role_grading")

# Formats whose answers feed the DZ4 4-bit study, plus the substrate
# finds named in the approved Stage 2 order.
DZ4_FORMATS = frozenset({
    "fp4_e2m1", "fp4_e1m2", "mxfp4", "nvfp4",
})
SUBSTRATE_FORMATS = frozenset({
    "int4", "sparsity_2_4", "sparsity_1_4",
})
ANCHOR_FORMATS = frozenset({"fp16", "bf16", "fp32", "fp64", "tf32", "int8"})

# Result statuses. BLOCKED is intentionally absent.
RESULT_STATUSES = (
    "ok", "emulated", "wall", "crash", "hang", "timeout", "needs-emulation", "not-applicable")
RUN_PATHS = ("native", "built", "emulated", "needs-emulation", "not-applicable")

DEFAULT_SENTINEL_EVERY = 25
DEFAULT_DRIFT_THRESHOLD = 0.15
DEFAULT_GROUP_BY = ("checkpoint", "kernel")
DEFAULT_SEED = 1

# Dry-run timing table: fake seconds, not measurements.
FAKE_FAMILY_BASE_S = {
    "rank_flip_block_scale": 0.004,
    "floor_ceiling_census": 0.002,
    "scale_statistics": 0.002,
    "accumulator_autopsy": 0.006,
    "lane_schism": 0.003,
    "pick_atlas": 0.008,
    "role_grading": 0.010,
    "sentinel": 0.001,
    "sentinel_set": 0.001,
}

# Additive catalogs registered by later phases (GPU probes, CPU probes).
# The planned AI format grid is unchanged.
REGISTERED_CATALOGS = {}


def register_catalog(name, cells_fn, family_base_s=None):
    """Register a named catalog the scheduler can order.

    cells_fn() must return a list of cell dicts. family_base_s is an
    optional dry-run timing table (fake seconds, not measurements).
    """
    REGISTERED_CATALOGS[name] = cells_fn
    if family_base_s:
        FAKE_FAMILY_BASE_S.update(family_base_s)
    return name


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cell_id(fmt, family, size, layout):
    return f"{fmt}/{family}/{size}/{layout}"


def is_deep(family, size):
    return size >= DEEP_SIZE and family in DEEP_FAMILIES


def value_tags_for(fmt, anomaly=False):
    tags = []
    if anomaly:
        tags.append("anomaly")
    if fmt in DZ4_FORMATS:
        tags.append("dz4_fp4")
    if fmt in SUBSTRATE_FORMATS:
        tags.append("substrate")
    if fmt in ANCHOR_FORMATS:
        tags.append("anchor")
    return tags


def value_score(cell):
    """Higher = answer matters more. Independent of predicted time."""
    tags = set(cell.get("value_tags") or [])
    score = 1.0
    if "anomaly" in tags:
        score += 8.0
    if "dz4_fp4" in tags:
        score += 6.0
    if "substrate" in tags:
        score += 5.0
    if "anchor" in tags:
        score += 2.0
    if cell.get("format_status") == "candidate_unmeasured":
        score *= 0.4
    return score


def make_cell(fmt, family, size, layout, *, format_status=None,
              accumulator="fp32", checkpoint=None, kernel=None,
              anomaly=False, m=None, n=None, k=None):
    deep = is_deep(family, size)
    shape_label = f"{size}^3"
    cell_key = cell_id(fmt, family, size, layout)
    if m and n and k and not (int(m) == int(n) == int(k) == int(size)):
        shape_label = f"{int(m)}x{int(n)}x{int(k)}"
        cell_key = f"{fmt}/{family}/{shape_label}/{layout}"
        size = max(int(m), int(n), int(k))
        deep = is_deep(family, size)
    cell = {
        "id": cell_key,
        "format": fmt,
        "family": family,
        "size": int(size),
        "shape": shape_label,
        "layout": layout,
        "accumulator": accumulator,
        "pilot_size": PILOT_SIZE,
        "pilot_reps": PILOT_REPS,
        "full_reps": 11 if int(size) >= 4096 else FULL_REPS,
        "depth": "deep" if deep else "shallow",
        "checkpoint": checkpoint or f"ckpt:{fmt}",
        "kernel": kernel or f"kern:{fmt}:{family}",
        "format_status": format_status,
        "value_tags": value_tags_for(fmt, anomaly=anomaly),
        "anomaly": bool(anomaly),
    }
    if m and n and k:
        cell["m"] = int(m)
        cell["n"] = int(n)
        cell["k"] = int(k)
    return cell


def gemm_type_allowed(entry):
    """True when a registry type may receive GEMM grid cells."""
    try:
        from questions.rules import is_gemm_type
        return is_gemm_type(entry)
    except ImportError:
        kind = (entry or {}).get("kind")
        return kind not in (
            "power-behavior", "axis", "method", "role",
            "cooperation", "boolean-matrix",
        )


def planned_catalog_filter_report(registry=None):
    """Counts for the per-type GEMM applicability filter."""
    if registry is None:
        registry = dtype_registry.load_registry()
    per_type = (len(PROBE_FAMILIES) * len(DEFAULT_SIZES)
                * len(DEFAULT_LAYOUTS))
    kept = []
    removed = []
    for entry in registry["types"]:
        if gemm_type_allowed(entry):
            kept.append(entry["name"])
        else:
            removed.append(entry["name"])
    raw_after = len(kept) * per_type
    deduped = len(planned_catalog(registry=registry))
    return {
        "n_types": len(registry["types"]),
        "nongemm_types": removed,
        "cells_before": len(registry["types"]) * per_type,
        "cells_removed": len(removed) * per_type,
        "cells_after": deduped,
        "layout_duplicates_removed": raw_after - deduped,
    }


DEEP_SIZES = (4096, 8192, 16384)
NATIVE_DEEP_FORMATS = frozenset({
    "fp16", "bf16", "fp32", "fp64", "int8", "fp8_e4m3", "fp8_e5m2",
})


def _free_vram_bytes():
    """Free device memory, or 0 when the live check cannot run."""
    try:
        from live_battery.runner import import_torch
        torch = import_torch()
        if torch is None or not torch.cuda.is_available():
            return 0
        free, _total = torch.cuda.mem_get_info()
        return int(free)
    except Exception:
        return 0


def deep_sizes_for(fmt, free_bytes=None):
    """Deep GEMM sizes. 16384 is included only when free memory allows."""
    if fmt not in NATIVE_DEEP_FORMATS:
        return ()
    sizes = [4096, 8192]
    item = 2 if fmt in ("fp16", "bf16", "fp8_e4m3", "fp8_e5m2") else (
        1 if fmt == "int8" else (8 if fmt == "fp64" else 4))
    need = 3 * 16384 * 16384 * item
    if free_bytes is None or free_bytes > int(need * 1.25):
        sizes.append(16384)
    return tuple(sizes)


def planned_catalog(registry=None, anomalies=None, deep=False, free_bytes=None):
    """Registry types x probe families x layout x size.

    Non-GEMM types (power_state_hold, rotation_incoherence, quant
    methods, and the other non-operand kinds) are filtered out.
    This is a planned grid for the scheduler to order. It is not a
    claim that every harness already exists, and it carries no
    measured numbers.
    """
    if registry is None:
        registry = dtype_registry.load_registry()
    anomalies = set(anomalies or ())
    cells = []
    for entry in registry["types"]:
        if not gemm_type_allowed(entry):
            continue
        fmt = entry["name"]
        status = entry.get("status")
        anomaly = fmt in anomalies
        sizes = list(DEFAULT_SIZES)
        if deep:
            sizes.extend(deep_sizes_for(fmt, free_bytes=free_bytes))
        for family in PROBE_FAMILIES:
            for size in sizes:
                for layout in DEFAULT_LAYOUTS:
                    cells.append(make_cell(
                        fmt, family, size, layout,
                        format_status=status, anomaly=anomaly))
        if deep and fmt in NATIVE_DEEP_FORMATS:
            for family in PROBE_FAMILIES:
                for layout in DEFAULT_LAYOUTS:
                    cells.append(make_cell(
                        fmt, family, 4096, layout,
                        format_status=status, anomaly=anomaly,
                        m=2048, n=2048, k=4096))
    return dedupe_fp8_int8_layouts(cells)


def dedupe_fp8_int8_layouts(cells):
    """Drop fp8/int8 cells whose requested layouts share one physical layout."""
    from live_battery.runner import predicted_fp8_int8_layout

    kept = []
    seen = {}
    for cell in cells:
        fmt = cell.get("format")
        if fmt not in ("fp8_e4m3", "fp8_e5m2", "int8"):
            kept.append(cell)
            continue
        physical = predicted_fp8_int8_layout(cell.get("layout"))
        key = (fmt, cell.get("family"), cell.get("shape"), physical)
        if key in seen:
            seen[key].setdefault("layout_aliases", []).append(cell.get("layout"))
            continue
        cell = dict(cell)
        cell["requested_layout"] = cell.get("layout")
        cell["physical_layout"] = physical
        cell["layout_aliases"] = []
        seen[key] = cell
        kept.append(cell)
    return kept


def fake_catalog():
    """Small deterministic catalog for dry-run and unit tests."""
    specs = [
        ("fp16", "pick_atlas", 64, "NN", False),
        ("fp16", "pick_atlas", 2048, "TT", False),
        ("fp16", "floor_ceiling_census", 64, "NN", False),
        ("bf16", "lane_schism", 256, "TN", False),
        ("fp8_e4m3", "accumulator_autopsy", 1024, "NT", True),
        ("fp4_e2m1", "rank_flip_block_scale", 256, "NN", False),
        ("fp4_e2m1", "pick_atlas", 2048, "TT", False),
        ("mxfp4", "scale_statistics", 64, "NN", False),
        ("int4", "pick_atlas", 256, "NN", False),
        ("sparsity_2_4", "lane_schism", 256, "TN", False),
        ("int8", "accumulator_autopsy", 1024, "NT", False),
        ("fp32", "role_grading", 2048, "NN", False),
        ("posit8", "floor_ceiling_census", 64, "NN", False),
        ("qtip", "role_grading", 1024, "TT", False),
        ("fp64", "scale_statistics", 256, "NN", False),
        ("nvfp4", "rank_flip_block_scale", 1024, "NT", False),
    ]
    cells = []
    for fmt, family, size, layout, anomaly in specs:
        status = "candidate_unmeasured" if fmt in ("posit8", "qtip", "fp4_e2m1") else None
        # Keep two formats on the same checkpoint so grouping is visible.
        checkpoint = "ckpt:shared-fp4" if fmt in ("fp4_e2m1", "mxfp4", "nvfp4") else None
        kernel = "kern:shared-wmma" if fmt in ("int4", "sparsity_2_4") else None
        cells.append(make_cell(
            fmt, family, size, layout,
            format_status=status, checkpoint=checkpoint, kernel=kernel,
            anomaly=anomaly))
    return cells


def sentinel_cell():
    cell = make_cell("fp16", "sentinel", PILOT_SIZE, "NN")
    cell["id"] = "sentinel/fp16/64/NN"
    cell["family"] = "sentinel"
    cell["depth"] = "shallow"
    cell["value_tags"] = ["sentinel"]
    return cell


def sentinel_set_cells():
    """The 9-item stack-upgrade set from campaigns/sentinel-set.json.

    Optional hook: battery runs these first on a new stack. Dry-run
    records simulated results; live GPU legs stay the owner step.
    """
    try:
        import regress
        return regress.sentinel_cells()
    except Exception:
        return []


def group_key(cell, fields=DEFAULT_GROUP_BY):
    parts = []
    for field in fields:
        parts.append(f"{field}={cell.get(field, '')}")
    return "|".join(parts)


def shuffle_groups(cells, seed, fields=DEFAULT_GROUP_BY):
    """Stable group order, seeded shuffle inside each group.

    Groups appear in first-seen order of the incoming list so a
    value-ordered list keeps its group ranking; only intra-group
    order is shuffled.
    """
    rng = random.Random(seed)
    groups = []
    index = {}
    for cell in cells:
        key = group_key(cell, fields)
        if key not in index:
            index[key] = len(groups)
            groups.append((key, []))
        groups[index[key]][1].append(cell)
    out = []
    recorded = []
    for key, members in groups:
        shuffled = list(members)
        rng.shuffle(shuffled)
        recorded.append({"group": key, "cell_ids": [c["id"] for c in shuffled]})
        out.extend(shuffled)
    return out, recorded


def fit_cost_model(pilot_results):
    """Per-family model from pilot timings (smallest size, one rep).

    Pilot gives one (size, reps) point per cell, so the family model is
    the median pilot time scaled by size and reps:

        t(size, reps) = median_pilot_s * (size / pilot_size) * reps

    Setup cost is tracked separately from measured group-setup times
    and is not folded into this per-cell term.
    """
    by_family = {}
    for row in pilot_results:
        if row.get("kind") == "sentinel":
            continue
        family = row.get("family")
        elapsed = row.get("elapsed_s")
        if family is None or elapsed is None:
            continue
        by_family.setdefault(family, []).append(float(elapsed))
    model = {"families": {}, "pilot_size": PILOT_SIZE, "pilot_reps": PILOT_REPS}
    for family, times in sorted(by_family.items()):
        times_sorted = sorted(times)
        mid = times_sorted[len(times_sorted) // 2]
        model["families"][family] = {
            "n": len(times_sorted),
            "median_pilot_s": mid,
            "min_pilot_s": times_sorted[0],
            "max_pilot_s": times_sorted[-1],
        }
    return model


def predict_cell_s(cell, model, *, size=None, reps=None):
    family = cell["family"]
    info = (model.get("families") or {}).get(family)
    if not info:
        # Unseen family: fall back to the global median of known families.
        known = [v["median_pilot_s"] for v in (model.get("families") or {}).values()]
        median = sorted(known)[len(known) // 2] if known else 0.0
    else:
        median = info["median_pilot_s"]
    size = cell["size"] if size is None else size
    reps = cell["full_reps"] if reps is None else reps
    pilot_size = model.get("pilot_size") or PILOT_SIZE
    scale = (float(size) / float(pilot_size)) * float(reps)
    return median * scale


def estimate_eta(cells, model, *, sentinel_every=DEFAULT_SENTINEL_EVERY,
                 sentinel_s=None, setup_costs=None, group_fields=DEFAULT_GROUP_BY):
    """ETA for the remaining full-run cells (stages 2+3), plus sentinels."""
    setup_costs = setup_costs or {}
    cell_s = 0.0
    seen_groups = set()
    setup_s = 0.0
    for cell in cells:
        cell_s += predict_cell_s(cell, model)
        key = group_key(cell, group_fields)
        if key not in seen_groups:
            seen_groups.add(key)
            setup_s += float(setup_costs.get(key, 0.0))
    n = len(cells)
    n_sent = (n // sentinel_every) if sentinel_every else 0
    if sentinel_s is None:
        known = [v["median_pilot_s"] for v in (model.get("families") or {}).values()]
        sentinel_s = sorted(known)[len(known) // 2] if known else 0.0
    sentinel_total = n_sent * float(sentinel_s)
    total = cell_s + setup_s + sentinel_total
    return {
        "cells": n,
        "cell_seconds": cell_s,
        "setup_seconds": setup_s,
        "sentinel_runs": n_sent,
        "sentinel_seconds": sentinel_total,
        "eta_seconds": total,
        "eta_human": format_duration(total),
    }


def format_duration(seconds):
    seconds = max(0.0, float(seconds))
    if seconds < 90:
        return f"{seconds:.1f}s"
    minutes = seconds / 60.0
    if minutes < 90:
        return f"{minutes:.1f}min"
    hours = minutes / 60.0
    return f"{hours:.2f}h"


def order_stage2(cells, model, *, seed, group_fields=DEFAULT_GROUP_BY):
    """Full runs that are not deep/slow, highest value per time first."""
    shallow = [c for c in cells if c.get("depth") != "deep"]
    scored = []
    for cell in shallow:
        pred = predict_cell_s(cell, model)
        vpt = value_score(cell) / pred if pred > 0 else value_score(cell) * 1e9
        scored.append((vpt, value_score(cell), cell["id"], cell, pred))
    scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
    ordered = [row[3] for row in scored]
    shuffled, groups = shuffle_groups(ordered, seed, group_fields)
    return shuffled, groups


def order_stage3(cells, model, *, seed, group_fields=DEFAULT_GROUP_BY):
    """Deep/slow cells last; within the tail, slower cells later."""
    deep = [c for c in cells if c.get("depth") == "deep"]
    scored = []
    for cell in deep:
        pred = predict_cell_s(cell, model)
        scored.append((pred, cell["id"], cell))
    scored.sort(key=lambda row: (row[0], row[1]))  # faster deep cells first
    ordered = [row[2] for row in scored]
    # Group, then put slower groups last. Shuffle stays inside each group.
    grouped, _ = shuffle_groups(ordered, seed + 1, group_fields)
    by_group = []
    index = {}
    for cell in grouped:
        key = group_key(cell, group_fields)
        if key not in index:
            index[key] = len(by_group)
            by_group.append((key, []))
        by_group[index[key]][1].append(cell)
    ranked = []
    for key, members in by_group:
        tmax = max(predict_cell_s(c, model) for c in members)
        ranked.append((tmax, key, members))
    ranked.sort(key=lambda row: (row[0], row[1]))
    out = []
    recorded = []
    for tmax, key, members in ranked:
        recorded.append({"group": key, "cell_ids": [c["id"] for c in members]})
        out.extend(members)
    return out, recorded


def assign_run_path(fmt, census):
    """Every format gets a path. Census may say native/built/emulated.

    Unmeasured formats take the emulation floor as the planned path.
    That assignment is a schedule choice, not a measured verdict.
    """
    info = (census.get("formats") or {}).get(fmt) or {}
    path = info.get("run_path")
    if path in RUN_PATHS:
        return path
    return "emulated"


def census_from_profiles(profile_dir=None, registry=None):
    """Read existing device profiles. Does not invent measurements.

    A format already graded native/shimmed/emulated in a profile keeps
    that path (shimmed is scheduled as built). Anything else is planned
    onto the emulation floor.
    """
    if registry is None:
        registry = dtype_registry.load_registry()
    if profile_dir is None:
        profile_dir = os.path.join(HERE, "chips")
    formats = {}
    sources = []
    if os.path.isdir(profile_dir):
        profile_files = []
        if os.path.basename(profile_dir) == "chips":
            for vendor in sorted(os.listdir(profile_dir)):
                vendor_dir = os.path.join(profile_dir, vendor)
                if not os.path.isdir(vendor_dir):
                    continue
                for chip in sorted(os.listdir(vendor_dir)):
                    cand = os.path.join(vendor_dir, chip, "profile.json")
                    if os.path.isfile(cand):
                        profile_files.append(cand)
        else:
            for name in sorted(os.listdir(profile_dir)):
                if name.endswith(".json"):
                    profile_files.append(os.path.join(profile_dir, name))
        for path in profile_files:
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, json.JSONDecodeError):
                continue
            cells = data.get("cells")
            if not isinstance(cells, dict):
                continue
            sources.append(path)
            for fmt, cell in cells.items():
                status = (cell or {}).get("status")
                mapped = None
                if status == "native":
                    mapped = "native"
                elif status == "shimmed":
                    mapped = "built"
                elif status == "emulated":
                    mapped = "emulated"
                elif status == "absent":
                    mapped = "emulated"  # floor: still a run path
                if mapped is None:
                    continue
                prev = formats.get(fmt)
                # Prefer a native find over a weaker path; never drop a path.
                rank = {"native": 3, "built": 2, "emulated": 1}
                if prev is None or rank[mapped] > rank[prev["run_path"]]:
                    formats[fmt] = {
                        "run_path": mapped,
                        "census_source": path,
                        "profile_status": status,
                    }
    for entry in registry["types"]:
        fmt = entry["name"]
        if fmt not in formats:
            formats[fmt] = {
                "run_path": "emulated",
                "census_source": "unmeasured-assigned-emulation-floor",
                "profile_status": "unknown",
            }
    return {"formats": formats, "profile_sources": sources}


def fake_census(cells):
    formats = {}
    for cell in cells:
        fmt = cell["format"]
        if fmt in formats:
            continue
        if fmt in ANCHOR_FORMATS or fmt in ("fp8_e4m3", "int8"):
            path = "native"
        elif fmt in SUBSTRATE_FORMATS:
            path = "built"
        else:
            path = "emulated"
        formats[fmt] = {
            "run_path": path,
            "census_source": "dry-run-fake",
            "profile_status": path,
        }
    return {"formats": formats, "profile_sources": ["dry-run"]}


def read_validity_live():
    """Clock / thermal / timer snapshot. UNKNOWN fields stay unknown."""
    report = {
        "mode": "live",
        "timer_resolution_s": None,
        "clocks": None,
        "thermals": None,
        "power": None,
        "reader": None,
        "notes": [],
    }
    try:
        import power_state_hold as psh
        report["timer_resolution_s"] = psh.timer_resolution_s()
    except Exception as exc:
        report["notes"].append(f"timer resolution unread: {exc}")
    try:
        import power_state_hold as psh
        reader = psh.open_reader()
        report["reader"] = type(reader).__name__
        adapters = reader.adapters()
        snaps = []
        for ad in adapters:
            act = reader.activity(ad["index"]) or {}
            pwr = reader.power_w(ad["index"]) or {}
            snaps.append({
                "name": ad.get("name"),
                "core_mhz": act.get("core_mhz"),
                "mem_mhz": act.get("mem_mhz"),
                "activity_pct": act.get("activity_pct"),
                "temp_c": act.get("temp_c"),
                "power_w": pwr.get("power_w"),
            })
        reader.close()
        report["clocks"] = snaps
        report["thermals"] = [s.get("temp_c") for s in snaps]
        report["power"] = [s.get("power_w") for s in snaps]
    except Exception as exc:
        report["notes"].append(f"clock/power/thermal reader unavailable: {exc}")
        report["clocks"] = "UNKNOWN"
        report["thermals"] = "UNKNOWN"
        report["power"] = "UNKNOWN"
    return report


def fake_validity():
    return {
        "mode": "dry-run",
        "timer_resolution_s": 1e-7,
        "clocks": [{"name": "fake-gpu", "core_mhz": 0, "mem_mhz": 0,
                    "activity_pct": 0, "temp_c": 40, "power_w": 20}],
        "thermals": [40],
        "power": [20],
        "reader": "FakeReader",
        "notes": ["dry-run fake validity snapshot; not a measurement"],
    }


def boundary_fields(cell, job_id, device, stack):
    found = stack.get("found") or {}
    pins = stack.get("pins") or {}
    return {
        "device": device,
        "rocm": found.get("rocm"),
        "driver": found.get("driver"),
        "clang": found.get("clang"),
        "hip": found.get("hip"),
        "rocm_pin": pins.get("rocm"),
        "clang_pin": pins.get("clang"),
        "driver_pin": pins.get("driver"),
        "shape": cell.get("shape"),
        "layout": cell.get("layout"),
        "accumulator": cell.get("accumulator"),
        "date": utc_now(),
        "job_id": job_id,
    }


def live_device_label(device_record, pin, torch_report=None):
    """Backend label for a torch run: index, PCI bus id, and inventory id."""
    device_record = device_record or {}
    pin = pin or {}
    torch_report = torch_report or {}
    index = pin.get("hip_index")
    if index is None:
        index = pin.get("torch_index")
    if index is None:
        index = "unknown"
    pci = (
        device_record.get("pci")
        or pin.get("pci")
        or torch_report.get("device_pci")
        or "unknown"
    )
    alias = None
    for item in device_record.get("aliases") or []:
        text = str(item)
        if text.startswith("gpu") or text in ("igpu", "cpu"):
            alias = text
            break
    alias = (
        alias
        or device_record.get("stable_id")
        or pin.get("inventory_id")
        or "unknown"
    )
    vendor = str(device_record.get("vendor") or pin.get("vendor") or "amd").lower()
    backend = "cuda" if vendor == "nvidia" else "hip"
    return f"torch:{backend}:{index} pci={pci} id={alias}"


def load_stack_defaults():
    lock_path = os.path.join(HERE, "upstream.lock.json")
    stack = {"rocm": None, "driver": None, "clang": None, "device": "unknown"}
    try:
        with open(lock_path, encoding="utf-8") as fh:
            lock = json.load(fh)
        stack["rocm"] = (lock.get("rocm") or {}).get("version")
        stack["driver"] = (lock.get("rocm") or {}).get("driver")
        clang = ((lock.get("source_trees") or {})
                 .get("staging-llvm") or {}).get("clang")
        stack["clang"] = clang
        devices = lock.get("devices") or []
        if devices:
            stack["device"] = devices[0].get("gfx") or devices[0].get("name")
    except (OSError, json.JSONDecodeError):
        pass
    stack["pins"] = {
        "rocm": stack.get("rocm"),
        "driver": stack.get("driver"),
        "clang": stack.get("clang"),
    }
    stack["found"] = found_stack_versions()
    return stack


def _version_token(text):
    if not text:
        return None
    for line in str(text).splitlines():
        for piece in line.replace(",", " ").split():
            if piece[:1].isdigit() and "." in piece:
                return piece.strip()
    return None


def found_stack_versions():
    """Versions found on this machine. Lock-file pins are not copied here."""
    import shutil
    import subprocess

    found = {"rocm": None, "clang": None, "driver": None, "hip": None}
    for path in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
        try:
            text = open(path, encoding="utf-8").read().strip()
        except OSError:
            text = ""
        if text:
            found["rocm"] = text.splitlines()[0].strip()
            break
    clang = shutil.which("clang") or shutil.which("amdclang")
    if clang:
        try:
            proc = subprocess.run(
                [clang, "--version"], capture_output=True, text=True, timeout=10)
            found["clang"] = _version_token((proc.stdout or "") + (proc.stderr or ""))
        except (OSError, subprocess.TimeoutExpired):
            found["clang"] = None
    return found


class ResultStore:
    """Append-only JSONL of finished cells, plus a small run state file."""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.results_path = os.path.join(out_dir, "results.jsonl")
        self.state_path = os.path.join(out_dir, "state.json")
        self.eta_path = os.path.join(out_dir, "eta.json")
        self.plan_path = os.path.join(out_dir, "plan.json")

    def finished_ids(self):
        ids = set()
        if not os.path.exists(self.results_path):
            return ids
        with open(self.results_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cid = row.get("cell_id")
                stage = row.get("stage")
                kind = row.get("kind")
                if cid and kind != "sentinel":
                    ids.add((stage, cid))
        return ids

    def append(self, row):
        with open(self.results_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def write_json(self, path, data):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)

    def save_state(self, state):
        self.write_json(self.state_path, state)

    def load_state(self):
        if not os.path.exists(self.state_path):
            return {}
        with open(self.state_path, encoding="utf-8") as fh:
            return json.load(fh)

    def load_results(self):
        rows = []
        if not os.path.exists(self.results_path):
            return rows
        with open(self.results_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows


def fake_elapsed(cell, *, size, reps, setup=False):
    base = FAKE_FAMILY_BASE_S.get(cell["family"], 0.003)
    t = base * (float(size) / float(PILOT_SIZE)) * float(reps)
    if setup:
        t += 0.02
    # Tiny deterministic jitter from the cell id so timings are not identical
    # but stay reproducible. This is simulation, not a measurement.
    jitter = (sum(ord(ch) for ch in cell["id"]) % 7) * 0.0001
    return t + jitter


class FakeRunner:
    """CPU stand-in: records fake timings, optional injected faults."""

    def __init__(self, *, walls=None, crashes=None, hangs=None,
                 sentinel_metric=1.0, drift_after=None, drift_metric=None):
        self.walls = set(walls or ())
        self.crashes = set(crashes or ())
        self.hangs = set(hangs or ())
        self.sentinel_metric = float(sentinel_metric)
        self.drift_after = drift_after
        self.drift_metric = drift_metric
        self.cells_run = 0
        self.sentinel_runs = 0
        self.last_setup_key = None

    def setup_cost(self, cell, group_fields):
        key = group_key(cell, group_fields)
        if key == self.last_setup_key:
            return 0.0
        self.last_setup_key = key
        return 0.02

    def run(self, cell, *, size, reps, stage):
        setup = 0.0
        elapsed = fake_elapsed(cell, size=size, reps=reps)
        status = "ok"
        wall_reason = None
        if cell["id"] in self.walls:
            status = "wall"
            wall_reason = "simulated wall hit"
        elif cell["id"] in self.crashes:
            status = "crash"
            wall_reason = "simulated crash"
        elif cell["id"] in self.hangs:
            status = "hang"
            wall_reason = "simulated hang"
        metric = None
        if cell.get("family") in ("sentinel", "sentinel_set"):
            metric = self.sentinel_metric
            self.sentinel_runs += 1
            # Drift is counted on battery cells, not on sentinel re-runs,
            # so the first sentinel can still establish the baseline.
            if (self.drift_after is not None
                    and self.cells_run >= self.drift_after
                    and self.drift_metric is not None):
                metric = float(self.drift_metric)
        else:
            self.cells_run += 1
        return {
            "status": status,
            "elapsed_s": elapsed + setup,
            "setup_s": setup,
            "metric": metric,
            "wall_reason": wall_reason,
            "simulated": True,
        }


class LiveRunner:
    """Live path: no GPU harness is bound in this copy of the suite.

    A live cell records a wall result naming the missing harness rather
    than parking the cell as BLOCKED. Stage 0 validity still runs.
    """

    def setup_cost(self, cell, group_fields):
        return 0.0

    def run(self, cell, *, size, reps, stage):
        return {
            "status": "wall",
            "elapsed_s": 0.0,
            "setup_s": 0.0,
            "metric": None,
            "wall_reason": (
                "no live harness bound for this battery cell in this "
                "tree; wall recorded as a result"
            ),
            "simulated": False,
        }


def drift_exceeds(baseline, current, threshold):
    if baseline is None or current is None:
        return False
    base = float(baseline)
    cur = float(current)
    if base == 0:
        return cur != 0 and abs(cur) > threshold
    return abs(cur - base) / abs(base) > float(threshold)


def plan_battery(cells, *, seed=DEFAULT_SEED, group_fields=DEFAULT_GROUP_BY,
                 cost_model=None):
    """Build the staged order. Stage 2/3 need a cost model; without one
    a unit model (every family median 1.0) is used so planning still
    produces a deterministic order for --plan-only.
    """
    if cost_model is None:
        cost_model = {
            "pilot_size": PILOT_SIZE,
            "families": {f: {"median_pilot_s": 1.0, "n": 0,
                             "min_pilot_s": 1.0, "max_pilot_s": 1.0}
                         for f in PROBE_FAMILIES},
        }
    stage1 = list(cells)  # catalog order; shuffle applied at run time
    stage1, groups1 = shuffle_groups(stage1, seed, group_fields)
    stage2, groups2 = order_stage2(cells, cost_model, seed=seed,
                                   group_fields=group_fields)
    stage3, groups3 = order_stage3(cells, cost_model, seed=seed,
                                   group_fields=group_fields)
    return {
        "stage1": stage1,
        "stage2": stage2,
        "stage3": stage3,
        "groups": {"stage1": groups1, "stage2": groups2, "stage3": groups3},
        "seed": seed,
        "group_by": list(group_fields),
    }


def run_battery(*, out_dir, dry_run=True, catalog="fake", seed=DEFAULT_SEED,
                sentinel_every=DEFAULT_SENTINEL_EVERY,
                drift_threshold=DEFAULT_DRIFT_THRESHOLD,
                group_fields=DEFAULT_GROUP_BY, resume=False,
                plan_only=False, runner=None, anomalies=None,
                stop_after=None, job_id=None, sentinel_set=False,
                device_record=None, pin=None, quick=False,
                max_cells=None, formats=None, sampler=None,
                torch_report=None, deep=False, free_bytes=None):
    store = ResultStore(out_dir)
    job_id = job_id or f"battery-{utc_now().replace(':', '').replace('-', '')}"
    stack = load_stack_defaults()
    if torch_report and torch_report.get("hip_version"):
        stack.setdefault("found", {})["hip"] = torch_report.get("hip_version")
    device = "dry-run-fake" if dry_run else live_device_label(
        device_record, pin, torch_report)
    started = __import__("time").time()
    torch_report = torch_report or {}

    if catalog == "planned":
        cells = planned_catalog(
            anomalies=anomalies, deep=deep, free_bytes=free_bytes)
    elif catalog == "fake":
        cells = fake_catalog()
    elif catalog in REGISTERED_CATALOGS:
        cells = REGISTERED_CATALOGS[catalog]()
    elif catalog == "questions":
        from questions.scheduler import question_cells
        cells = question_cells()
    elif catalog == "dtype-matrix":
        from dtype_matrix.scheduler import dtype_matrix_cells
        cells = dtype_matrix_cells()
    elif catalog == "ai-boxes":
        from ai_boxes.scheduler import ai_box_cells
        cells = ai_box_cells()
    else:
        raise ValueError(f"unknown catalog {catalog!r}")

    if formats:
        wanted = {str(f).strip() for f in formats if str(f).strip()}
        cells = [c for c in cells if c.get("format") in wanted]
    if max_cells is not None:
        cells = cells[: max(0, int(max_cells))]
        if stop_after is None:
            stop_after = int(max_cells)

    if dry_run:
        validity = fake_validity()
        census = fake_census(cells)
        if runner is None:
            runner = FakeRunner()
    else:
        validity = read_validity_live()
        if runner is None:
            from live_battery.census import probe_device_census
            from live_battery.runner import TorchLiveRunner
            runner = TorchLiveRunner(
                device_index=int((pin or {}).get("torch_index") or 0),
                device_info=pin or {},
                sampler=sampler,
            )
            census = probe_device_census(
                runner, formats=sorted({c["format"] for c in cells}))
            runner.census = census
        else:
            census = getattr(runner, "census", None) or census_from_profiles()

    for cell in cells:
        cell["run_path"] = assign_run_path(cell["format"], census)

    finished = store.finished_ids() if resume else set()
    state = store.load_state() if resume else {}
    sentinel = sentinel_cell()
    sentinel["run_path"] = "native"
    stack_sentinels = sentinel_set_cells() if sentinel_set else []
    for cell in stack_sentinels:
        cell["run_path"] = "native"

    store.write_json(os.path.join(out_dir, "stage0.json"), {
        "validity": validity,
        "census": {
            "formats": census["formats"],
            "profile_sources": census.get("profile_sources"),
            "policy": "BLOCKED is not a status; every cell has a run path",
        },
        "job_id": job_id,
        "date": utc_now(),
        "dry_run": dry_run,
    })

    plan = plan_battery(cells, seed=seed, group_fields=group_fields)
    store.write_json(store.plan_path, {
        "seed": seed,
        "group_by": list(group_fields),
        "sentinel_every": sentinel_every,
        "sentinel_set": bool(sentinel_set),
        "sentinel_set_ids": [c["id"] for c in stack_sentinels],
        "drift_threshold": drift_threshold,
        "catalog": catalog,
        "n_cells": len(cells),
        "stage1_ids": [c["id"] for c in plan["stage1"]],
        "stage2_ids": [c["id"] for c in plan["stage2"]],
        "stage3_ids": [c["id"] for c in plan["stage3"]],
        "groups": plan["groups"],
        "dry_run": dry_run,
        "job_id": job_id,
    })

    if plan_only:
        return {
            "job_id": job_id,
            "n_cells": len(cells),
            "plan": plan,
            "validity": validity,
            "census": census,
            "dry_run": dry_run,
        }

    setup_costs = dict(state.get("setup_costs") or {})
    sentinel_baseline = state.get("sentinel_baseline")
    drift_active = bool(state.get("drift_active"))
    cells_since_sentinel = int(state.get("cells_since_sentinel") or 0)
    ran = 0

    def write_cell_result(cell, stage, outcome, *, size, reps, kind="cell"):
        row = {
            "kind": kind,
            "cell_id": cell["id"],
            "stage": stage,
            "format": cell["format"],
            "family": cell["family"],
            "layout": outcome.get("physical_layout") or outcome.get("layout") or cell.get("layout"),
            "requested_layout": outcome.get("requested_layout") or cell.get("requested_layout") or cell.get("layout"),
            "physical_layout": outcome.get("physical_layout") or cell.get("physical_layout"),
            "layout_aliases": cell.get("layout_aliases"),
            "needs_executor": outcome.get("needs_executor"),
            "needs_executor_reason": outcome.get("needs_executor_reason"),
            "a_dtype": outcome.get("a_dtype"),
            "b_dtype": outcome.get("b_dtype"),
            "out_dtype": outcome.get("out_dtype"),
            "compute_path": outcome.get("compute_path"),
            "shape": outcome.get("shape") or cell.get("shape"),
            "blas_backend": outcome.get("blas_backend"),
            "allow_tf32": outcome.get("allow_tf32"),
            "hipblaslt_workspace_kib": outcome.get("hipblaslt_workspace_kib"),
            "workspace": outcome.get("workspace"),
            "nan_check": outcome.get("nan_check"),
            "run_path": cell.get("run_path"),
            "status": outcome["status"],
            "elapsed_s": outcome["elapsed_s"],
            "setup_s": outcome.get("setup_s") or 0.0,
            "size": size,
            "reps": outcome.get("reps") or reps,
            "warmup": outcome.get("warmup"),
            "inner_iters": outcome.get("inner_iters"),
            "metric": outcome.get("metric"),
            "metric_unit": outcome.get("metric_unit"),
            "wall_reason": outcome.get("wall_reason"),
            "drift_flagged": bool(drift_active),
            "seed": seed,
            "group": group_key(cell, group_fields),
            "simulated": bool(outcome.get("simulated")),
            "device_name": outcome.get("device_name"),
            "gfx_id": outcome.get("gfx_id"),
            "elapsed_reps_s": outcome.get("elapsed_reps_s"),
            "elapsed_median_s": outcome.get("elapsed_median_s"),
            "elapsed_min_s": outcome.get("elapsed_min_s"),
            "elapsed_max_s": outcome.get("elapsed_max_s"),
            "power_w_avg": outcome.get("power_w_avg"),
            "power_note": outcome.get("power_note"),
            "emulation": outcome.get("emulation"),
            "boundary": boundary_fields(cell, job_id, device, stack),
        }
        if outcome.get("run_path"):
            row["run_path"] = outcome.get("run_path")
        if row["status"] not in RESULT_STATUSES:
            raise RuntimeError(f"illegal result status {row['status']!r}")
        store.append(row)
        return row

    def maybe_sentinel(stage, *, force=False):
        nonlocal sentinel_baseline, drift_active, cells_since_sentinel
        if sentinel_every <= 0:
            return
        if not force and cells_since_sentinel < sentinel_every:
            return
        outcome = runner.run(sentinel, size=PILOT_SIZE, reps=FULL_REPS, stage=stage)
        metric = outcome.get("metric")
        if metric is None:
            metric = outcome.get("elapsed_s")
        flagged = False
        if sentinel_baseline is None:
            sentinel_baseline = metric
        elif drift_exceeds(sentinel_baseline, metric, drift_threshold):
            drift_active = True
            flagged = True
        else:
            drift_active = False
        write_cell_result(sentinel, stage, outcome, size=PILOT_SIZE, reps=FULL_REPS,
                          kind="sentinel")
        store.append({
            "kind": "sentinel_check",
            "stage": stage,
            "baseline": sentinel_baseline,
            "metric": metric,
            "threshold": drift_threshold,
            "drift": flagged or drift_active,
            "date": utc_now(),
            "job_id": job_id,
        })
        cells_since_sentinel = 0

    def run_stage(stage, stage_cells, *, size_fn, reps_fn):
        nonlocal cells_since_sentinel, ran, setup_costs
        results = []
        for cell in stage_cells:
            if (stage, cell["id"]) in finished:
                continue
            maybe_sentinel(stage)
            setup_s = runner.setup_cost(cell, group_fields)
            key = group_key(cell, group_fields)
            if setup_s:
                setup_costs[key] = setup_s
            size = size_fn(cell)
            reps = reps_fn(cell)
            outcome = runner.run(cell, size=size, reps=reps, stage=stage)
            outcome["setup_s"] = setup_s
            row = write_cell_result(cell, stage, outcome, size=size, reps=reps)
            results.append(row)
            finished.add((stage, cell["id"]))
            cells_since_sentinel += 1
            ran += 1
            store.save_state({
                "job_id": job_id,
                "seed": seed,
                "setup_costs": setup_costs,
                "sentinel_baseline": sentinel_baseline,
                "drift_active": drift_active,
                "cells_since_sentinel": cells_since_sentinel,
                "last_stage": stage,
                "last_cell": cell["id"],
                "dry_run": dry_run,
            })
            if stop_after is not None and ran >= stop_after:
                return results, True
        return results, False

    # Baseline sentinel before any battery cell, then every N cells.
    maybe_sentinel(0, force=True)

    if quick:
        return _finish_run(
            store, job_id, cells, {"families": {}}, {}, dry_run, runner,
            sampler, started, device, True, stopped=False,
            torch_report=torch_report)

    # Optional: the 9-item stack-upgrade set runs first on a new stack.
    if sentinel_set:
        for cell in stack_sentinels:
            if (0, cell["id"]) in finished:
                continue
            outcome = runner.run(cell, size=PILOT_SIZE, reps=FULL_REPS, stage=0)
            write_cell_result(cell, 0, outcome, size=PILOT_SIZE, reps=FULL_REPS,
                              kind="sentinel_set")
            finished.add((0, cell["id"]))

    # Stage 1 pilot
    pilot_rows, stopped = run_stage(
        1, plan["stage1"],
        size_fn=lambda c: c["pilot_size"],
        reps_fn=lambda c: c["pilot_reps"])
    all_results = store.load_results()
    pilot_for_model = [r for r in all_results
                       if r.get("stage") == 1 and r.get("kind") == "cell"]
    model = fit_cost_model(pilot_for_model)
    # After a partial pilot, still ETA the full catalog from whatever
    # pilot rows exist; if the pilot was stopped early the model may
    # cover only some families.
    eta = estimate_eta(
        cells, model, sentinel_every=sentinel_every,
        setup_costs=setup_costs, group_fields=group_fields)
    eta["model"] = model
    eta["job_id"] = job_id
    eta["date"] = utc_now()
    store.write_json(store.eta_path, eta)

    if stopped:
        return _finish_run(
            store, job_id, cells, model, eta, dry_run, runner, sampler,
            started, device, quick, stopped=True, torch_report=torch_report)

    # Re-plan stage 2/3 now that the cost model exists.
    plan = plan_battery(cells, seed=seed, group_fields=group_fields,
                        cost_model=model)
    store.write_json(store.plan_path, {
        "seed": seed,
        "group_by": list(group_fields),
        "sentinel_every": sentinel_every,
        "sentinel_set": bool(sentinel_set),
        "sentinel_set_ids": [c["id"] for c in stack_sentinels],
        "drift_threshold": drift_threshold,
        "catalog": catalog,
        "n_cells": len(cells),
        "stage1_ids": [c["id"] for c in plan["stage1"]],
        "stage2_ids": [c["id"] for c in plan["stage2"]],
        "stage3_ids": [c["id"] for c in plan["stage3"]],
        "groups": plan["groups"],
        "dry_run": dry_run,
        "job_id": job_id,
        "cost_model": model,
    })

    _, stopped = run_stage(
        2, plan["stage2"],
        size_fn=lambda c: c["size"],
        reps_fn=lambda c: c["full_reps"])
    if stopped:
        return _finish_run(
            store, job_id, cells, model, eta, dry_run, runner, sampler,
            started, device, quick, stopped=True, torch_report=torch_report)

    _, stopped = run_stage(
        3, plan["stage3"],
        size_fn=lambda c: c["size"],
        reps_fn=lambda c: c["full_reps"])
    return _finish_run(
        store, job_id, cells, model, eta, dry_run, runner, sampler,
        started, device, quick, stopped=stopped, torch_report=torch_report)


def _finish_run(store, job_id, cells, model, eta, dry_run, runner, sampler,
                started, device, quick, stopped=False, torch_report=None):
    summary = _summary(
        store, job_id, cells, model, eta, dry_run, stopped=stopped)
    summary["stage"] = "stage-0" if quick else (
        "dry-run" if dry_run else "full")
    summary["quick"] = bool(quick)
    summary["duration_s"] = round(__import__("time").time() - started, 4)
    summary["device"] = device
    summary["warmup"] = 3
    summary["timed_reps"] = FULL_REPS
    summary["rep_policy"] = (
        "every measured live cell uses at least 3 warm-ups and 5 timed reps")
    summary["device_name"] = getattr(runner, "device_name", None)
    summary["gfx_id"] = getattr(runner, "gfx_id", None)
    torch_report = torch_report or {}
    summary["torch_version"] = torch_report.get("torch_version")
    summary["hip_version"] = torch_report.get("hip_version")
    if torch_report.get("device_name"):
        summary["device_name"] = torch_report.get("device_name")
    elif not summary.get("device_name"):
        names = torch_report.get("device_names") or []
        summary["device_name"] = names[0] if names else None
    if torch_report.get("device_pci"):
        summary["device_pci"] = torch_report.get("device_pci")
    if sampler is not None:
        series = sampler.stop()
        summary["power_samples"] = series.get("n") or 0
        if series.get("power_unavailable"):
            summary["power_unavailable"] = series.get("power_unavailable")
        watts = [
            sample.get("power_w") for sample in (series.get("samples") or [])
            if sample.get("power_w") is not None
        ]
        summary["power_w_avg"] = (sum(watts) / len(watts)) if watts else None
        summary["power_cell_note"] = (
            "per-cell power_w_avg is null when no hwmon sample falls in "
            "that cell window; summary power_w_avg is the run average"
        )
        store.write_json(os.path.join(store.out_dir, "power.json"), series)
    else:
        summary["power_samples"] = 0
    _write_live_artifacts(store, summary)
    return summary


def _write_live_artifacts(store, summary):
    from live_battery.hygiene import write_submission_artifacts
    rows = store.load_results()
    write_submission_artifacts(store.out_dir, summary, rows)


def _summary(store, job_id, cells, model, eta, dry_run, stopped=False):
    rows = store.load_results()
    cell_rows = [r for r in rows if r.get("kind") == "cell"]
    measured = sum(
        1 for r in cell_rows
        if r.get("status") == "ok" and r.get("run_path") != "emulated")
    emulated = sum(
        1 for r in cell_rows
        if r.get("status") == "ok" and r.get("run_path") == "emulated")
    skipped = sum(1 for r in cell_rows if r.get("status") == "needs-emulation")
    not_applicable = sum(
        1 for r in cell_rows if r.get("status") == "not-applicable")
    walls = sum(1 for r in cell_rows if r.get("status") == "wall")
    return {
        "job_id": job_id,
        "dry_run": dry_run,
        "stopped": stopped,
        "n_cells": len(cells),
        "n_results": len(cell_rows),
        "eta": eta,
        "model": model,
        "out_dir": store.out_dir,
        "drift_flagged": sum(1 for r in cell_rows if r.get("drift_flagged")),
        "walls": walls,
        "measured": measured,
        "emulated": emulated,
        "skipped": skipped,
        "needs_emulation": skipped,
        "not_applicable": not_applicable,
        "stage": "dry-run" if dry_run else "full",
    }


def format_summary(summary):
    eta = summary.get("eta") or {}
    lines = [
        f"AnyChip battery job {summary['job_id']}",
        f"mode: {'dry-run' if summary['dry_run'] else 'live'}",
        f"cells: {summary['n_cells']}  results written: {summary['n_results']}",
        f"ETA (full run, from pilot cost model): {eta.get('eta_human', '?')} "
        f"({eta.get('eta_seconds', 0):.4f}s simulated/predicted)",
        f"walls recorded: {summary['walls']}  drift-flagged results: "
        f"{summary['drift_flagged']}",
        f"output: {summary['out_dir']}",
    ]
    if summary.get("stopped"):
        lines.append("run stopped early; finished cells are on disk and resume will skip them")
    return "\n".join(lines) + "\n"


def parse_group_by(text):
    fields = tuple(part.strip() for part in text.split(",") if part.strip())
    if not fields:
        raise argparse.ArgumentTypeError("group-by needs at least one field")
    return fields


def _gpu_present():
    """True when an adapter lists a GPU, or the historical /dev/kfd path exists."""
    try:
        from adapters import gpu_devices
        if gpu_devices():
            return True
    except Exception:
        pass
    return os.path.exists("/dev/kfd")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="simulate cells and timings on CPU (no GPU); default")
    ap.add_argument("--live", action="store_true",
                    help="explicit live opt-in; dry-run is the default")
    ap.add_argument("--json", action="store_true",
                    help="print the stable JSON schema")
    ap.add_argument("--catalog", default=None,
                    help="fake = small dry-run catalog; planned = registry x families; "
                         "questions = Phase 12 question axis; "
                         "dtype-matrix = Phase 13 dtype-matrix families; "
                         "gpu-probes = Phase 6 non-AI GPU families; "
                         "platform-probes = Phase 8 platform families")
    ap.add_argument("--gpu-probes", action="store_true",
                    help="order the Phase 6 GPU probe catalog")
    ap.add_argument("--platform-probes", action="store_true",
                    help="order the Phase 8 platform probe catalog")
    ap.add_argument("--out", default="battery-run",
                    help="output directory for results, plan, ETA, state")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--sentinel-every", type=int, default=DEFAULT_SENTINEL_EVERY)
    ap.add_argument("--sentinel-set", action="store_true",
                    help="run the 9-item stack-upgrade sentinel set first")
    ap.add_argument("--drift-threshold", type=float, default=DEFAULT_DRIFT_THRESHOLD)
    ap.add_argument("--group-by", type=parse_group_by,
                    default=DEFAULT_GROUP_BY,
                    help="comma-separated cell fields, default checkpoint,kernel")
    ap.add_argument("--resume", action="store_true",
                    help="skip cells already written under --out")
    ap.add_argument("--plan-only", action="store_true",
                    help="write Stage 0 + the staged plan, do not run cells")
    ap.add_argument("--stop-after", type=int, default=None,
                    help="stop after N newly run cells (resume testing)")
    ap.add_argument("--quick", action="store_true",
                    help="stage-0 only: validity, selected-device census, no full grid")
    ap.add_argument("--max-cells", type=int, default=None,
                    help="limit the catalog to the first N cells")
    ap.add_argument("--formats", default=None,
                    help="comma-separated format names to keep")
    ap.add_argument("--deep", action="store_true",
                    help="add 4096/8192/16384 and 2048x2048x4096 GEMM shapes")
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--cpu-probes", action="store_true",
                    help="order and run Phase 7 CPU probe families")
    ap.add_argument("--cpu-probes-live", action="store_true",
                    help="with --cpu-probes, use live iteration counts")
    ap.add_argument("--device", default=None,
                    help="inventory stable id or alias (gpu0, igpu, npu0, cpu)")
    ap.add_argument("--class", dest="device_class", default=None,
                    help="run every device of this class (gpu, npu, cpu, ...)")
    ap.add_argument("--system", action="store_true",
                    help="whole-system run: each device's applicable families")
    ap.add_argument("--concurrent", action="store_true",
                    help="with --system, run devices together and record interference")
    ap.add_argument("--fixtures", default=None,
                    help="inventory fixture JSON labelled FIXTURE DATA")
    ap.add_argument("--gaps-only", action="store_true",
                    help="plan only missing / UNVERIFIED coverage gaps")
    ap.add_argument("--confirm-subset", action="store_true",
                    help="plan the headline confirmation subset plus clock/attribution")
    ap.add_argument("--rerun-all", action="store_true",
                    help="plan a full rerun of every family")
    ap.add_argument("--chip", default=None,
                    help="chip-id for coverage-aware modes")
    args = ap.parse_args(argv)

    if args.gaps_only or args.confirm_subset or args.rerun_all:
        from chip_layout.coverage import coverage_for_chip, CONFIRM_SUBSET
        chip_id = args.chip or args.device or "gfx1201"
        try:
            coverage = coverage_for_chip(chip_id)
        except KeyError as exc:
            print(f"battery_scheduler: {exc}", file=sys.stderr)
            return 2
        if args.rerun_all:
            mode = "rerun-all"
            cells = [{"id": row.get("family"), "kind": "rerun"}
                     for row in coverage.get("done") or []]
            cells.extend({"id": row.get("item"), "kind": "gap"}
                         for row in coverage.get("missing") or [])
        elif args.gaps_only and args.confirm_subset:
            mode = "gaps-plus-confirm-subset"
            cells = [{"id": row.get("item"), "kind": "gap"}
                     for row in (coverage.get("recommended_plan") or {}).get("gaps") or []]
            cells.extend({"id": row.get("id"), "kind": "confirm",
                          "why": row.get("why")}
                         for row in CONFIRM_SUBSET)
        elif args.gaps_only:
            mode = "gaps-only"
            cells = [{"id": row.get("item"), "kind": "gap"}
                     for row in (coverage.get("recommended_plan") or {}).get("gaps") or []]
        else:
            mode = "confirm-subset"
            cells = [{"id": row.get("id"), "kind": "confirm",
                      "why": row.get("why")}
                     for row in CONFIRM_SUBSET]
        plan = {
            "mode": mode,
            "chip_id": coverage.get("chip_id"),
            "dry_run": True,
            "n_cells": len(cells),
            "cells": cells,
            "coverage": coverage,
            "note": "coverage-aware scheduler mode; dry-run default",
        }
        from pathlib import Path as _P
        out_dir = _P(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "plan.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8")
        if args.json:
            print(json.dumps(plan, indent=2, sort_keys=True, default=str))
        else:
            print(f"coverage mode {mode}: {len(cells)} planned cells for {chip_id}")
        return 0

    # Dry-run --device still writes a device plan. Live --device pins
    # the chosen GPU and continues into the battery.
    live_one_device = bool(args.live and args.device and not args.device_class
                           and not args.system)
    if (args.device or args.device_class or args.system) and not live_one_device:
        from inventory.collect import collect_inventory, write_inventory
        from inventory.run import plan_runs
        from inventory.select import resolve_selection
        inventory = collect_inventory(fixtures=args.fixtures)
        selection = resolve_selection(
            inventory, device=args.device, device_class=args.device_class,
            system=args.system)
        if selection.get("missing"):
            print(f"battery_scheduler: unknown device {args.device!r}",
                  file=sys.stderr)
            return 2
        plan = plan_runs(
            inventory, selection, concurrent=args.concurrent,
            dry_run=True if (args.dry_run or args.plan_only or args.catalog == "fake"
                             or not args.dry_run) else False)
        # Selection dry-run is the CI path; live multi-device runs stay
        # the owner step and still record walls rather than BLOCKED.
        if not args.dry_run and not args.plan_only:
            plan["dry_run"] = False
            plan["note"] = (
                "per-chip/system live execution is the owner step; "
                "this invocation records the plan")
        question_axis = None
        if args.catalog == "questions":
            try:
                import questions  # noqa: F401
            except ImportError as exc:
                print(f"battery_scheduler: questions catalog missing: {exc}",
                      file=sys.stderr)
                return 2
            from questions.catalog import load_catalog
            from questions.scheduler import cells_for_device, gemm_filter_report
            catalog = load_catalog()
            question_axis = {
                "axis": "question",
                "source": catalog["source"],
                "label": catalog.get("label"),
                "devices": [],
                "n_cells": 0,
                "gemm_filter": gemm_filter_report(),
                "verification": "UNVERIFIED",
            }
            for dev in selection.get("selected") or []:
                cells = cells_for_device(dev, catalog=catalog)
                per_format = {}
                for cell in cells:
                    per_format[cell["format"]] = per_format.get(cell["format"], 0) + 1
                question_axis["devices"].append({
                    "stable_id": dev.get("stable_id"),
                    "class": dev.get("class"),
                    "n_cells": len(cells),
                    "per_format": per_format,
                    "status": dev.get("status"),
                })
                question_axis["n_cells"] += len(cells)
            plan["question_axis"] = question_axis
        os.makedirs(args.out, exist_ok=True)
        write_inventory(plan, os.path.join(args.out, "device-plan.json"))
        write_inventory(inventory, os.path.join(args.out, "inventory.json"))
        if args.json:
            print(json.dumps({
                "schema": "anychip.battery.device-plan.v1",
                "plan": plan,
                "inventory": inventory,
                "question_axis": question_axis,
                "dry_run": True,
            }, indent=2, sort_keys=True, default=str))
            return 0
        print(
            f"planned {plan['n_devices']} device(s) mode={plan['mode']} "
            f"serial={plan['serial']} concurrent={plan['concurrent']}; "
            f"wrote {args.out}/device-plan.json")
        for dev in plan.get("devices") or []:
            print(f"  {dev.get('stable_id')} class={dev.get('class')} "
                  f"families={len(dev.get('families') or [])} "
                  f"status={dev.get('status')}")
        if plan.get("interference"):
            print("  interference family recorded")
        if question_axis:
            src = ("FIXTURE DATA" if question_axis.get("label")
                   else question_axis.get("source"))
            print(f"question axis: {question_axis['n_cells']} cells "
                  f"source={src}")
            for row in question_axis["devices"]:
                print(f"  {row['stable_id']} class={row['class']} "
                      f"question_cells={row['n_cells']}")
                for fmt, n in sorted((row.get("per_format") or {}).items()):
                    print(f"    {fmt}: {n}")
            filt = question_axis.get("gemm_filter") or {}
            print(f"GEMM filter removed {filt.get('cells_removed')} cells")
        return 0

    try:
        import gpu_probes  # noqa: F401  registers the gpu-probes catalog
    except ImportError as exc:
        print(f"battery_scheduler: gpu_probes catalog not registered: {exc}",
              file=sys.stderr)
    try:
        import platform_probes  # noqa: F401  registers platform-probes
    except ImportError as exc:
        print(f"battery_scheduler: platform_probes catalog not registered: {exc}",
              file=sys.stderr)
    try:
        import questions  # noqa: F401  registers the questions catalog
    except ImportError as exc:
        print(f"battery_scheduler: questions catalog not registered: {exc}",
              file=sys.stderr)
    try:
        import dtype_matrix  # noqa: F401  registers the dtype-matrix catalog
    except ImportError as exc:
        print(f"battery_scheduler: dtype_matrix catalog not registered: {exc}",
              file=sys.stderr)
    try:
        import ai_boxes  # noqa: F401  registers the ai-boxes catalog
    except ImportError as exc:
        print(f"battery_scheduler: ai_boxes catalog not registered: {exc}",
              file=sys.stderr)

    if args.live and args.dry_run:
        print("battery_scheduler: cannot combine --live with --dry-run",
              file=sys.stderr)
        return 2
    # Phase 14: dry-run is the default. Live needs --live.
    dry_run = not args.live
    if args.catalog == "fake":
        dry_run = True
    catalog = args.catalog or ("fake" if dry_run else "planned")
    if args.cpu_probes:
        import cpu_probe
        cells = cpu_probe.cpu_probe_cells()
        if args.plan_only or dry_run:
            os.makedirs(args.out, exist_ok=True)
            plan_path = os.path.join(args.out, "cpu-probes-plan.json")
            payload = {"families": list(cpu_probe.CPU_PROBE_FAMILIES),
                       "cells": cells, "mode": "plan"}
            with open(plan_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            if args.json:
                print(json.dumps({
                    "schema": "anychip.battery.cpu-probes-plan.v1",
                    **payload,
                    "out": plan_path,
                }, indent=2, sort_keys=True))
            else:
                print(f"planned {len(cells)} CPU probe cells; wrote {plan_path}")
            return 0
        mode = "live" if args.cpu_probes_live else "smoke"
        report = cpu_probe.run_families(mode=mode)
        cpu_probe.write_outputs(report, args.out)
        print(f"ran {len(cells)} CPU probe families; wrote {args.out}/cpu-probes.json")
        return 0
    if args.gpu_probes:
        catalog = "gpu-probes"
    if args.platform_probes:
        catalog = "platform-probes"
    pin = None
    device_record = None
    sampler = None
    if not dry_run:
        from live_battery.device import pin_selected_device, resolve_run_device
        from live_battery.sampler import PowerSampler
        try:
            device_record = resolve_run_device(
                args.device, fixtures=args.fixtures)
        except ValueError as exc:
            print(f"battery_scheduler: {exc}", file=sys.stderr)
            return 2
        try:
            pin = pin_selected_device(device_record)
        except ValueError as exc:
            print(f"battery_scheduler: {exc}", file=sys.stderr)
            return 2
        if not args.plan_only:
            sampler = PowerSampler(pci=(device_record or {}).get("pci")).start()
        from live_battery.preflight import format_preflight, probe_torch
        from live_battery.device import verify_pinned_device
        from live_battery.runner import import_torch
        torch_report = probe_torch()
        sys.stdout.write(format_preflight(torch_report))
        if not torch_report.get("ok"):
            if sampler is not None:
                sampler.stop()
            return 2
        try:
            seen = verify_pinned_device(device_record, pin, import_torch())
        except ValueError as exc:
            if sampler is not None:
                sampler.stop()
            print(f"battery_scheduler: {exc}", file=sys.stderr)
            return 2
        torch_report = dict(torch_report)
        torch_report["device_name"] = seen.get("name")
        torch_report["device_pci"] = seen.get("pci")
        if pin is not None:
            pin["torch_device_name"] = seen.get("name")
            pin["torch_device_pci"] = seen.get("pci")
    else:
        torch_report = None

    summary = run_battery(
        out_dir=args.out,
        dry_run=dry_run,
        catalog=catalog,
        seed=args.seed,
        sentinel_every=args.sentinel_every,
        sentinel_set=args.sentinel_set,
        drift_threshold=args.drift_threshold,
        group_fields=args.group_by,
        resume=args.resume,
        plan_only=args.plan_only,
        stop_after=args.stop_after,
        job_id=args.job_id,
        device_record=device_record,
        pin=pin,
        quick=args.quick,
        max_cells=args.max_cells,
        formats=(
            [p.strip() for p in args.formats.split(",") if p.strip()]
            if args.formats else None),
        sampler=sampler,
        torch_report=torch_report,
        deep=bool(getattr(args, "deep", False)),
        free_bytes=_free_vram_bytes() if getattr(args, "deep", False) else None,
    )
    if args.plan_only:
        axis_payload = None
        if catalog == "planned":
            filt = planned_catalog_filter_report()
            if not args.json:
                print(
                    f"GEMM applicability filter removed {filt['cells_removed']} "
                    f"cells ({', '.join(filt['nongemm_types'])}); "
                    f"{filt['cells_after']} remain of {filt['cells_before']}")
        if catalog == "questions":
            from questions.catalog import load_catalog
            from questions.expand import expand_all
            qcat = load_catalog()
            expansion = expand_all(catalog=qcat)
            axis_payload = {
                "axis": "question",
                "source": qcat["source"],
                "label": qcat.get("label"),
                "n_cells": expansion["n_instances_dtype"],
                "per_format": expansion["per_format"],
                "verification": "UNVERIFIED",
                "gemm_filter": planned_catalog_filter_report(),
            }
            plan_path = os.path.join(args.out, "question-axis.json")
            with open(plan_path, "w", encoding="utf-8") as fh:
                json.dump(axis_payload, fh, indent=2, sort_keys=True)
                fh.write("\n")
            if not args.json:
                src = "FIXTURE DATA" if qcat.get("fixture") else "committed catalog"
                print(f"question axis source: {src}")
                print(f"question axis cells: {expansion['n_instances_dtype']}")
                print("per-format counts (from the expander):")
                for name, n in expansion["per_format"].items():
                    print(f"  {name}: {n}")
        if catalog == "dtype-matrix":
            from dtype_matrix.scheduler import cell_counts, filter_report
            counts = cell_counts()
            filt = filter_report()
            axis_payload = {
                "axis": "dtype_matrix",
                "n_cells": counts["n_cells"],
                "per_family": counts["per_family"],
                "per_dtype": counts["per_dtype"],
                "filter": filt,
                "verification": "UNVERIFIED",
            }
            plan_path = os.path.join(args.out, "dtype-matrix-axis.json")
            with open(plan_path, "w", encoding="utf-8") as fh:
                json.dump(axis_payload, fh, indent=2, sort_keys=True)
                fh.write("\n")
            if not args.json:
                print("dtype-matrix axis: Phase 13 families x applicable dtypes")
                print(f"dtype-matrix cells: {counts['n_cells']}")
                print(f"applicability filter removed {filt['cells_removed']} type-slots")
                print("per-family counts:")
                for name, n in counts["per_family"].items():
                    print(f"  {name}: {n}")
                print("per-dtype counts:")
                for name, n in counts["per_dtype"].items():
                    print(f"  {name}: {n}")
        if catalog == "ai-boxes":
            from ai_boxes.families import FAMILIES
            from ai_boxes.scheduler import cell_counts
            counts = cell_counts()
            axis_payload = {
                "axis": "ai_boxes",
                "n_cells": counts["n_cells"],
                "per_family": counts["per_family"],
                "per_box": counts["per_box"],
                "verification": "UNVERIFIED",
            }
            plan_path = os.path.join(args.out, "ai-boxes-axis.json")
            with open(plan_path, "w", encoding="utf-8") as fh:
                json.dump(axis_payload, fh, indent=2, sort_keys=True)
                fh.write("\n")
            if not args.json:
                print("ai-boxes axis: Phase 11 families x boxes")
                print(f"ai-boxes cells: {counts['n_cells']}")
                print("per-family counts:")
                for name, n in counts["per_family"].items():
                    print(f"  {name}: {n}")
                print("per-box counts:")
                for name, n in counts["per_box"].items():
                    print(f"  {name}: {n}")
                print("families: " + ", ".join(FAMILIES))
        if args.json:
            plan_payload = {
                "schema": "anychip.battery.plan.v1",
                "catalog": catalog,
                "n_cells": summary["n_cells"],
                "dry_run": True,
                "plan_only": True,
                "out": args.out,
                "job_id": summary.get("job_id"),
                "axis": axis_payload,
            }
            plan_path = os.path.join(args.out, "plan.json")
            if os.path.isfile(plan_path):
                with open(plan_path, encoding="utf-8") as fh:
                    plan_payload["plan"] = json.load(fh)
            print(json.dumps(plan_payload, indent=2, sort_keys=True, default=str))
            return 0
        print(f"planned {summary['n_cells']} cells; wrote {args.out}/plan.json")
        return 0
    if args.json:
        print(json.dumps({
            "schema": "anychip.battery.run.v1",
            "summary": summary,
            "dry_run": dry_run,
        }, indent=2, sort_keys=True, default=str))
        return 0
    sys.stdout.write(format_summary(summary))
    eta = summary.get("eta") or {}
    print(f"cost model families: {', '.join(sorted((summary.get('model') or {}).get('families') or {}))}")
    print(f"ETA saved to {os.path.join(args.out, 'eta.json')}: {eta.get('eta_human')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
