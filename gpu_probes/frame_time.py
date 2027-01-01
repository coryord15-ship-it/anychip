"""Frame-time consistency: stutter from shader compile, paging, clocks.

Reports nearest-rank p50 / p99 / p99.9 of recorded frame times.
Averages are not the score. Parsing is CPU-testable from fixtures.
"""
from __future__ import annotations

from gpu_probes.common import (
    LIVE_COMMANDS,
    boundary,
    frame_percentiles,
    ok_record,
    utc_date,
    wall_record,
)

FAMILY = "frame_time"
KIND = "frame_time"
CAUSES = ("shader_compile", "paging", "clock_change", "steady")


def parse_frame_series(payload):
    """Return {cause: [ms, ...]} from a fixture or live dump."""
    payload = payload or {}
    series = {}
    raw = payload.get("series") or {}
    if isinstance(raw, dict):
        for cause, values in raw.items():
            series[cause] = [float(v) for v in values]
    frames = payload.get("frames") or []
    for row in frames:
        cause = row.get("cause") or "steady"
        series.setdefault(cause, []).append(float(row["ms"]))
    return series


def score_series(series):
    scored = {}
    for cause, values in (series or {}).items():
        scored[cause] = frame_percentiles(values)
    return scored


def stutter_ratio(scored, cause, baseline="steady"):
    """p99(cause) / p99(baseline). None if either percentile is missing."""
    a = (scored.get(cause) or {}).get("p99")
    b = (scored.get(baseline) or {}).get("p99")
    if a is None or b is None or b == 0:
        return None
    return float(a) / float(b)


def score_fixture(payload, *, sku_id=None, device=None):
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    series = parse_frame_series(payload)
    scored = score_series(series)
    if payload.get("status") == "wall" or not scored:
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "no frame-time samples",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
        )
    metrics = {
        "percentiles": scored,
        "stutter_p99_ratio": {
            cause: stutter_ratio(scored, cause)
            for cause in CAUSES if cause != "steady"
        },
        "statistic": "nearest_rank_percentile",
        "kind": KIND,
        "note": "p50/p99/p99.9 only; averages are not reported as the score",
    }
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "present-loop",
        date=payload.get("date") or utc_date(),
        source_record=payload.get("source_record"),
    )
    return ok_record(
        FAMILY, metrics,
        device=device or payload.get("device"),
        sku_id=sku_id or payload.get("sku_id"),
        fixture=fixture,
        kind=KIND,
        evidence=payload.get("evidence") or payload.get("source_record"),
        note=payload.get("note") or (
            "Frame-time percentiles from the present/submit loop. "
            "Not mixed with kernel microbenchmark throughput."),
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def live_command():
    return LIVE_COMMANDS[FAMILY]
