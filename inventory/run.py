"""Dry-run and plan per-chip or whole-system probe schedules."""
from __future__ import annotations

from adapters.base import utc_now
from inventory.families import INTERFERENCE_FAMILY, families_for
from inventory.stamp import stamp_record


def plan_runs(inventory, selection, *, concurrent=False, dry_run=True):
    selected = list(selection.get("selected") or [])
    serial = not concurrent
    device_plans = []
    for dev in selected:
        families = families_for(dev)
        walls = []
        if dev.get("status") != "available":
            walls.append({
                "status": "wall",
                "reason": dev.get("status_reason") or dev.get("status"),
                "device_status": dev.get("status"),
            })
        if dev.get("class") == "npu":
            walls.append({
                "status": "wall",
                "reason": "NPU probe runs are not implemented",
            })
        cells = []
        for family in families:
            cells.append(stamp_record({
                "id": f"{dev.get('stable_id')}/{family}",
                "device": dev.get("stable_id"),
                "class": dev.get("class"),
                "family": family,
                "status": "wall" if walls else ("planned" if dry_run else "ok"),
                "dry_run": dry_run,
            }, sclk_stamp=dev.get("sclk_stamp")))
        device_plans.append({
            "stable_id": dev.get("stable_id"),
            "class": dev.get("class"),
            "status": dev.get("status"),
            "aliases": dev.get("aliases"),
            "families": families,
            "n_families": len(families),
            "cells": cells,
            "walls": walls,
        })
    interference = None
    if selection.get("system") and concurrent:
        interference = stamp_record({
            "family": INTERFERENCE_FAMILY,
            "kind": "interference",
            "status": "wall" if dry_run else "ok",
            "dry_run": dry_run,
            "shared": ["power", "thermal", "pcie", "memory_bandwidth"],
            "note": (
                "Concurrent whole-system run. Interference on shared power, "
                "thermal, PCIe, and memory bandwidth is its own result "
                "family. Dry-run records the family; live numbers are the "
                "owner step."
            ),
            "measured": None,
        })
    return {
        "mode": selection.get("mode"),
        "system": bool(selection.get("system")),
        "concurrent": bool(concurrent),
        "serial": serial,
        "dry_run": dry_run,
        "generated": utc_now(),
        "devices": device_plans,
        "n_devices": len(device_plans),
        "interference": interference,
        "counting_basis": (
            selected[0].get("counting_basis") if selected else None),
        "sclk_stamp": None,
        "boundary": {
            "device": "system" if selection.get("system") else (
                (selected[0].get("stable_id") if selected else None)),
            "adapter": "inventory",
            "date": utc_now()[:10],
            "sclk_stamp": None,
        },
    }
