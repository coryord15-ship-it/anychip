"""Coverage summary for a chip that already has committed records."""
from __future__ import annotations

import json
from pathlib import Path

from chip_layout.paths import find_chip, repo_root

HEADLINE_ANCHORS = (
    "iu4_wmma_dense",
    "iu8_wmma_dense",
    "f16_wmma_dense",
    "swmmac_sparse_headlines",
    "clock_attribution_check",
)

CONFIRM_SUBSET = (
    {
        "id": "confirm-iu4-dense",
        "family": "iu4_wmma",
        "why": "dense INT4 WMMA headline rig",
    },
    {
        "id": "confirm-iu8-dense",
        "family": "iu8_wmma",
        "why": "dense INT8 WMMA headline rig",
    },
    {
        "id": "confirm-f16-dense",
        "family": "f16_wmma",
        "why": "dense FP16 WMMA headline rig",
    },
    {
        "id": "confirm-sparse-headlines",
        "family": "swmmac_2_4_sparse",
        "why": "sparse headline rigs",
    },
    {
        "id": "confirm-clock-attribution",
        "family": "clock_attribution",
        "why": "sclk stamp and hwmon/PCI/HIP attribution check",
    },
)


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _stack_from_profile(profile):
    stacks = []
    seen = set()

    def add(boundary):
        if not isinstance(boundary, dict):
            return
        key = (
            boundary.get("rocm"),
            boundary.get("driver"),
            boundary.get("clang"),
            boundary.get("date"),
        )
        if key in seen:
            return
        seen.add(key)
        stacks.append({
            "rocm": boundary.get("rocm"),
            "driver": boundary.get("driver"),
            "clang": boundary.get("clang"),
            "date": boundary.get("date"),
            "device": boundary.get("device"),
        })

    for cell in (profile.get("cells") or {}).values():
        add((cell or {}).get("boundary"))
    substrate = profile.get("substrate") or {}
    for entry in substrate.values():
        if isinstance(entry, dict):
            add(entry.get("boundary"))
    return stacks


def _done_families(profile):
    done = []
    cells = profile.get("cells") or {}
    measured_cells = [
        name for name, cell in cells.items()
        if (cell or {}).get("status") in ("native", "shimmed", "emulated", "absent")
    ]
    if measured_cells:
        done.append({
            "family": "capability_grid",
            "n_cells": len(measured_cells),
            "configs": ["grid protocol 2048^3"],
        })
    substrate = profile.get("substrate") or {}
    for key, entry in substrate.items():
        if not isinstance(entry, dict):
            continue
        configs = []
        settlement = entry.get("settlement") or {}
        if settlement.get("feedback_matched_fb1"):
            configs.append("FB1")
        if settlement.get("best_config"):
            configs.append("best_config")
        measured = entry.get("measured_eff_tops") or {}
        if measured:
            configs.append("sparse settlement")
        done.append({
            "family": key,
            "n_cells": 1,
            "configs": configs or ["recorded"],
            "measurement_class": entry.get("measurement_class"),
        })
    return done


def _missing(profile):
    missing = []
    cells = profile.get("cells") or {}
    if not cells:
        missing.append({
            "item": "capability_grid",
            "status": "UNVERIFIED",
            "why": "profile has no measured cells yet",
        })
    for name, cell in cells.items():
        status = (cell or {}).get("status")
        if status in (None, "unknown"):
            missing.append({
                "item": f"cell:{name}",
                "status": "UNVERIFIED",
                "why": "cell unmeasured or unknown",
            })
    if profile.get("kind") == "gpu" and not (profile.get("substrate") or {}):
        missing.append({
            "item": "substrate_headlines",
            "status": "UNVERIFIED",
            "why": "no dense/sparse substrate records",
        })
    missing.append({
        "item": "live_full_battery",
        "status": "UNVERIFIED",
        "why": "fresh full battery run is the owner step",
    })
    return missing


def coverage_for_chip(chip_id, root=None):
    root = Path(root) if root else repo_root()
    vendor, cid, folder = find_chip(chip_id, root=root)
    profile = {}
    if (folder / "profile.json").is_file():
        profile = _read_json(folder / "profile.json")
    units = []
    records_dir = folder / "records"
    if records_dir.is_dir():
        for unit in sorted(p for p in records_dir.iterdir() if p.is_dir()):
            units.append(unit.name)
    done = _done_families(profile)
    n_units = len(units)
    for row in done:
        row["n_units"] = n_units
        row["stack"] = _stack_from_profile(profile)
    missing = _missing(profile)
    gaps = [m for m in missing if m.get("item") != "live_full_battery"]
    return {
        "vendor": vendor,
        "chip_id": cid,
        "path": str(folder.relative_to(root)),
        "n_units": n_units,
        "units": units,
        "done": done,
        "missing": missing,
        "stack_versions": _stack_from_profile(profile),
        "recommended_plan": {
            "mode": "gaps_plus_confirm_subset",
            "gaps": gaps,
            "confirm_subset": list(CONFIRM_SUBSET),
            "rerun_everything": {
                "available": True,
                "flag": "--rerun-all",
                "note": "optional; default recommendation is gaps plus confirmation subset",
            },
        },
        "scheduler_modes": ["--gaps-only", "--confirm-subset", "--rerun-all"],
    }


def format_coverage(coverage):
    lines = [
        f"Coverage for {coverage.get('vendor')}/{coverage.get('chip_id')}",
        f"units: {coverage.get('n_units')} ({', '.join(coverage.get('units') or []) or 'none'})",
        "already done:",
    ]
    for row in coverage.get("done") or []:
        stacks = row.get("stack") or []
        stack_txt = "; ".join(
            f"ROCm {s.get('rocm')} driver {s.get('driver')} clang {s.get('clang')}"
            for s in stacks[:3]
        ) or "stack unrecorded"
        lines.append(
            f"  - {row.get('family')}: {row.get('n_units')} unit(s), "
            f"configs {', '.join(row.get('configs') or [])}; {stack_txt}"
        )
    lines.append("missing / UNVERIFIED:")
    for row in coverage.get("missing") or []:
        lines.append(f"  - {row.get('item')}: {row.get('status')} ({row.get('why')})")
    plan = coverage.get("recommended_plan") or {}
    lines.append("recommended plan: run the GAPS, plus a confirmation subset:")
    for row in plan.get("confirm_subset") or []:
        lines.append(f"  - {row.get('id')}: {row.get('why')}")
    lines.append("optional: rerun everything with --rerun-all")
    return "\n".join(lines) + "\n"
