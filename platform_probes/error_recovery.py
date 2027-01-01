"""GPU hang / driver reset / memory-error recovery.

Default path is non-destructive: search for an existing hang repro,
read reset/RAS sysfs when present, and record walls otherwise.
Destructive or hang tests require --allow-destructive (default off)
and print a warning.
"""
from __future__ import annotations

from pathlib import Path

from platform_probes.common import (
    DESTRUCTIVE_WARNING,
    HANG_REPRO_NOTE,
    LIVE_COMMANDS,
    boundary,
    find_hang_repro,
    ok_record,
    read_text,
    utc_date,
    wall_record,
)

FAMILY = "error_recovery"


def ras_census(sysfs_drm="/sys/class/drm"):
    root = Path(sysfs_drm)
    rows = []
    if not root.is_dir():
        return rows
    for card in sorted(root.glob("card[0-9]*")):
        device = card / "device"
        ras = device / "ras"
        entry = {
            "card": card.name,
            "gpu_recover": (read_text(device / "gpu_recover") or "").strip()
            or None,
            "ras_present": ras.is_dir(),
            "ras_files": sorted(p.name for p in ras.iterdir()) if ras.is_dir()
            else [],
        }
        rows.append(entry)
    return rows


def score_recovery(payload):
    payload = payload or {}
    recovered = payload.get("recovered")
    after = payload.get("after_reset") or {}
    return {
        "hang_observed": payload.get("hang_observed"),
        "reset_observed": payload.get("reset_observed"),
        "memory_error_observed": payload.get("memory_error_observed"),
        "recovered": recovered,
        "post_reset_memcpy_ok": after.get("memcpy_ok"),
        "clean_recovery": (
            True if recovered is True and after.get("memcpy_ok") is True
            else False if recovered is False
            else None
        ),
    }


def score_fixture(payload, *, sku_id=None, device=None):
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    repro_hits = payload.get("hang_repro_hits")
    if repro_hits is None:
        repro_hits = find_hang_repro()
    recovery = score_recovery(payload)
    if payload.get("status") == "wall" and not payload.get("ras"):
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "no recovery observation",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
            extra={
                "hang_repro_hits": repro_hits,
                "hang_repro_note": HANG_REPRO_NOTE,
                "destructive_default": "off",
            },
        )
    metrics = {
        **recovery,
        "ras": payload.get("ras") or [],
        "hang_repro_hits": repro_hits,
        "hang_repro_present": bool(repro_hits),
        "hang_repro_note": HANG_REPRO_NOTE,
        "destructive_allowed": bool(payload.get("destructive_allowed")),
        "destructive_default": "off",
        "warning": DESTRUCTIVE_WARNING,
    }
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "error-recovery",
        date=payload.get("date") or utc_date(),
        source_record=payload.get("source_record"),
    )
    status_ok = any(
        recovery.get(k) is not None
        for k in ("recovered", "hang_observed", "reset_observed",
                  "memory_error_observed")
    ) or bool(payload.get("ras") is not None)
    if not status_ok and payload.get("status") != "ok":
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "no recovery observation",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
        )
    return ok_record(
        FAMILY, metrics,
        device=device or payload.get("device"),
        sku_id=sku_id or payload.get("sku_id"),
        fixture=fixture,
        kind="recovery",
        evidence=payload.get("evidence") or payload.get("source_record"),
        note=payload.get("note") or HANG_REPRO_NOTE,
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def live_command():
    return LIVE_COMMANDS[FAMILY]
