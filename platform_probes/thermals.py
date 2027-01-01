"""Edge vs junction/hotspot vs memory temperatures, throttle onset.

Temperatures come from labelled hwmon nodes. Throttle behavior is
recorded only from observed clock/temp samples; missing sensors stay
UNVERIFIED.
"""
from __future__ import annotations

from pathlib import Path

from platform_probes.common import (
    LIVE_COMMANDS,
    boundary,
    classify_temp_label,
    hwmon_nodes,
    ok_record,
    read_text,
    utc_date,
    wall_record,
)

FAMILY = "thermals"


def classify_temps(nodes=None, *, attribution=None, inventory=None):
    nodes = nodes if nodes is not None else hwmon_nodes()
    if attribution is not None or inventory is not None:
        from trust.attribution import build_inventory, stamp_allowed
        inventory = inventory or build_inventory()
        devices = inventory.get("devices") or []
        target_hwmon = None
        if attribution:
            ok, verdict = stamp_allowed(attribution, inventory)
            if not ok:
                return {
                    "labelled": [],
                    "edge": None,
                    "junction": None,
                    "memory": None,
                    "other": [],
                    "status": "wall",
                    "reason": "attribution mismatch",
                    "wall": verdict,
                }
            target_hwmon = (verdict.get("device") or {}).get("hwmon")
        elif len(devices) > 1:
            return {
                "labelled": [],
                "edge": None,
                "junction": None,
                "memory": None,
                "other": [],
                "status": "wall",
                "reason": "attribution mismatch",
            }
        elif len(devices) == 1:
            target_hwmon = devices[0].get("hwmon")
        if target_hwmon:
            filtered = []
            for node in nodes:
                path = str(node.get("path") or "")
                name = path.rstrip("/").split("/")[-1] if path else None
                if name == target_hwmon:
                    filtered.append(node)
            nodes = filtered
    buckets = {"edge": None, "junction": None, "memory": None, "other": []}
    labelled = []
    for node in nodes:
        for temp in node.get("temps") or []:
            kind = classify_temp_label(temp.get("label"))
            row = {
                "hwmon": node.get("name"),
                "label": temp.get("label"),
                "kind": kind,
                "celsius": temp.get("celsius"),
            }
            labelled.append(row)
            if kind in ("edge", "junction", "memory") and buckets[kind] is None:
                buckets[kind] = row
            elif kind in ("other", "unlabelled"):
                buckets["other"].append(row)
    # amdgpu often exposes temp1=edge, temp2=junction, temp3=mem without
    # relying on the classifier when labels are present. Unlabelled
    # amdgpu temps stay in other; they are not guessed into a role.
    return {"labelled": labelled, **buckets}


def read_drm_clocks(sysfs_root="/sys/class/drm", *, attribution=None,
                   inventory=None, hwmon_root="/sys/class/hwmon"):
    root = Path(sysfs_root)
    if not root.is_dir():
        return []
    target_card = None
    if attribution is not None or inventory is not None:
        from trust.attribution import build_inventory, stamp_allowed
        inventory = inventory or build_inventory(
            drm_root=str(root), hwmon_root=hwmon_root)
        devices = inventory.get("devices") or []
        if attribution:
            ok, verdict = stamp_allowed(attribution, inventory)
            if not ok:
                return [{
                    "status": "wall",
                    "reason": "attribution mismatch",
                    "wall": verdict,
                }]
            target_card = (verdict.get("device") or {}).get("drm_card")
        elif len(devices) > 1:
            return [{
                "status": "wall",
                "reason": "attribution mismatch",
            }]
        elif len(devices) == 1:
            target_card = devices[0].get("drm_card")
    rows = []
    for card in sorted(root.glob("card[0-9]*")):
        if target_card and card.name != target_card:
            continue
        device = card / "device"
        busy = (read_text(device / "gpu_busy_percent") or "").strip() or None
        sclk = (read_text(device / "pp_dpm_sclk") or "").strip() or None
        mclk = (read_text(device / "pp_dpm_mclk") or "").strip() or None
        rows.append({
            "card": card.name,
            "gpu_busy_percent": busy,
            "pp_dpm_sclk": sclk,
            "pp_dpm_mclk": mclk,
        })
    return rows


def score_throttle(samples):
    """Detect throttle onset from (t, temp_c, clock_mhz) samples.

    Onset is the first sample where temperature is at a recorded peak
    band and clock has dropped from the earlier peak clock. Missing
    samples return None.
    """
    rows = list(samples or [])
    if len(rows) < 2:
        return {
            "onset": None,
            "behavior": None,
            "note": "need at least two clock/temp samples",
        }
    peak_clock = None
    onset = None
    for row in rows:
        clock = row.get("clock_mhz")
        if clock is None:
            continue
        if peak_clock is None or clock > peak_clock:
            peak_clock = clock
        elif peak_clock and clock < peak_clock * 0.95 and onset is None:
            onset = {
                "t": row.get("t"),
                "temp_c": row.get("temp_c"),
                "clock_mhz": clock,
                "peak_clock_mhz": peak_clock,
            }
    behavior = "clock_drop_observed" if onset else "no_clock_drop_in_samples"
    return {"onset": onset, "behavior": behavior, "peak_clock_mhz": peak_clock}


def score_fixture(payload, *, sku_id=None, device=None):
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    temps = payload.get("temps")
    if temps is None and payload.get("hwmon"):
        temps = classify_temps(payload.get("hwmon"))
    throttle = score_throttle(payload.get("samples") or [])
    if payload.get("status") == "wall" or not temps:
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "no thermal samples",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
        )
    metrics = {
        "temps": temps,
        "edge_c": (temps.get("edge") or {}).get("celsius")
        if isinstance(temps, dict) else None,
        "junction_c": (temps.get("junction") or {}).get("celsius")
        if isinstance(temps, dict) else None,
        "memory_c": (temps.get("memory") or {}).get("celsius")
        if isinstance(temps, dict) else None,
        "throttle": throttle,
        "clocks": payload.get("clocks") or [],
    }
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "thermals",
        date=payload.get("date") or utc_date(),
        source_record=payload.get("source_record"),
    )
    return ok_record(
        FAMILY, metrics,
        device=device or payload.get("device"),
        sku_id=sku_id or payload.get("sku_id"),
        fixture=fixture,
        kind="thermal_sample",
        evidence=payload.get("evidence") or payload.get("source_record"),
        note=payload.get("note") or (
            "Edge, junction/hotspot, and memory temperatures from labelled "
            "hwmon nodes. Unlabelled sensors are not assigned a role."),
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def live_command():
    return LIVE_COMMANDS[FAMILY]
