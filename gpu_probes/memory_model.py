"""Memory-model litmus tests: atomics, ordering, coherence.

Scores outcome histograms from message-passing, store-buffer, IRIW,
and atomic-add coherence tests. A forbidden outcome under the claimed
model is a counted result, not a BLOCKED status.
"""
from __future__ import annotations

from gpu_probes.common import (
    LIVE_COMMANDS,
    boundary,
    ok_record,
    utc_date,
    wall_record,
)

FAMILY = "memory_model"
KIND = "litmus"
TESTS = ("mp", "sb", "iriw", "atomic_add")

# Outcomes that a sequentially consistent GPU must not observe.
# The harness records the counts; it does not invent a pass.
FORBIDDEN = {
    "mp": ("flag1_data0",),
    "sb": ("r0_0_r1_0",),
    "iriw": ("seen_01_10",),
    "atomic_add": ("final_mismatch",),
}


def score_histogram(name, histogram, iterations=None):
    histogram = dict(histogram or {})
    forbidden_keys = FORBIDDEN.get(name) or ()
    forbidden = sum(int(histogram.get(k) or 0) for k in forbidden_keys)
    total = int(iterations) if iterations is not None else sum(
        int(v) for v in histogram.values())
    return {
        "test": name,
        "histogram": histogram,
        "iterations": total,
        "forbidden": forbidden,
        "forbidden_keys": list(forbidden_keys),
        "observed_forbidden": forbidden > 0,
    }


def score_atomic_coherence(final_value, expected):
    if final_value is None or expected is None:
        return {"final": final_value, "expected": expected, "match": None}
    return {
        "final": int(final_value),
        "expected": int(expected),
        "match": int(final_value) == int(expected),
    }


def score_fixture(payload, *, sku_id=None, device=None):
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    tests = {}
    raw = payload.get("tests") or {}
    for name in TESTS:
        row = raw.get(name)
        if not row:
            continue
        tests[name] = score_histogram(
            name, row.get("histogram"), row.get("iterations"))
    atomic = payload.get("atomic_add") or {}
    coherence = score_atomic_coherence(
        atomic.get("final"), atomic.get("expected"))
    if payload.get("status") == "wall" or (not tests and coherence["match"] is None):
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "no litmus histograms",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
        )
    metrics = {
        "tests": tests,
        "atomic_add": coherence,
        "kind": KIND,
        "any_forbidden": any(
            t.get("observed_forbidden") for t in tests.values())
        or (coherence["match"] is False),
    }
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "litmus",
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
            "Litmus outcome counts. Forbidden observations are results."),
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def live_command():
    return LIVE_COMMANDS[FAMILY]
