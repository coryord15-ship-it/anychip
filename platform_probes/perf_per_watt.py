"""Performance per watt per format.

A perf/W figure is emitted only when both a throughput and a power
reading exist for that format. Otherwise the row stays UNVERIFIED.
Kernel microbenchmarks are never mixed with library GEMM or tok/s.
"""
from __future__ import annotations

from platform_probes.common import (
    LIVE_COMMANDS,
    PMLOG_NOTE,
    boundary,
    ok_record,
    perf_per_watt,
    utc_date,
    wall_record,
)

FAMILY = "perf_per_watt"


def score_formats(rows):
    out = []
    for row in rows or []:
        throughput = row.get("throughput")
        power_w = row.get("power_w")
        value = perf_per_watt(throughput, power_w)
        out.append({
            "format": row.get("format") or row.get("id"),
            "throughput": throughput,
            "unit": row.get("unit"),
            "kind": row.get("kind"),
            "power_w": power_w,
            "perf_per_watt": value,
            "verdict": "UNVERIFIED" if value is None else "measured",
            "note": (
                None if value is not None else
                "perf/W UNVERIFIED: throughput or power missing"
            ),
        })
    return out


def score_fixture(payload, *, sku_id=None, device=None):
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    rows = score_formats(payload.get("formats") or [])
    if payload.get("status") == "wall" or not rows:
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "no format throughput/power pairs",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
            extra={"pmlog_note": PMLOG_NOTE},
        )
    metrics = {
        "formats": rows,
        "pmlog_note": PMLOG_NOTE,
        "windows_pmlog_9070_power": payload.get(
            "windows_pmlog_9070_power", "not_exposed_on_owner_windows_driver"),
        "linux_hwmon": payload.get("linux_hwmon"),
    }
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "perf-per-watt",
        date=payload.get("date") or utc_date(),
        source_record=payload.get("source_record"),
    )
    return ok_record(
        FAMILY, metrics,
        device=device or payload.get("device"),
        sku_id=sku_id or payload.get("sku_id"),
        fixture=fixture,
        kind="efficiency",
        evidence=payload.get("evidence") or payload.get("source_record"),
        note=payload.get("note") or (
            "perf/W only when both throughput and power exist. " + PMLOG_NOTE),
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def live_command():
    return LIVE_COMMANDS[FAMILY]
