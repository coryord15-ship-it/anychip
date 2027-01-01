"""FP64 / scientific math throughput and ULP error vs a CPU reference.

Throughput is a kernel microbenchmark. It is never mixed with the
library GEMM FP64 row on the compute section. Accuracy is ULP error
of device results against binary64 reference values.
"""
from __future__ import annotations

from gpu_probes.common import (
    LIVE_COMMANDS,
    boundary,
    ok_record,
    ulp_error_f64,
    utc_date,
    wall_record,
)

FAMILY = "fp64_math"
KIND = "kernel_microbench"


def score_ulp_pairs(pairs):
    """pairs: list of {op, measured, reference}."""
    rows = []
    max_ulp = None
    for item in pairs or []:
        measured = item.get("measured")
        reference = item.get("reference")
        ulp = None
        if measured is not None and reference is not None:
            ulp = ulp_error_f64(measured, reference)
        rows.append({
            "op": item.get("op"),
            "measured": measured,
            "reference": reference,
            "ulp": ulp,
        })
        if ulp is not None:
            max_ulp = ulp if max_ulp is None else max(max_ulp, ulp)
    return {"pairs": rows, "max_ulp": max_ulp, "n": len(rows)}


def score_fixture(payload, *, sku_id=None, device=None):
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    throughput = payload.get("fp64_gflops")
    ulp = score_ulp_pairs(payload.get("pairs") or [])
    if payload.get("status") == "wall" or (
            throughput is None and ulp["max_ulp"] is None):
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "no FP64 throughput or ULP samples",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
        )
    metrics = {
        "fp64_gflops": throughput,
        "kind": KIND,
        "ulp": ulp,
        "ops": payload.get("ops"),
        "seconds": payload.get("seconds"),
    }
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "fp64-fma",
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
            "FP64 kernel microbenchmark and ULP vs CPU binary64. "
            "Not mixed with library GEMM TFLOPS."),
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def live_command():
    return LIVE_COMMANDS[FAMILY]
