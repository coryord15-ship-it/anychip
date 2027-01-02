"""Pinned GEMM census against the owner-rig hand numbers.

`anychip census --pinned` reruns the gated hand cells and fails when a
measured rate is below 90% of the committed hand-run reference
(more than 10% under). The tolerance is printed with the result.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "pinned_hand_census.json"


def load_reference(path=None):
    path = Path(path or REFERENCE)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("provenance") != "hand-run, owner rig":
        raise ValueError("pinned census reference is not marked hand-run, owner rig")
    return data


def compare_pinned(reference, measurements):
    """Compare measured metrics to the hand reference.

    Gate cells fail the command when the engine is more than 10% below
    the hand number, or when the cell did not produce a metric.
    """
    fraction = float(reference.get("fail_below_fraction") or 0.9)
    by_id = {row.get("id"): row for row in measurements or []}
    rows = []
    failed = False
    for cell in reference.get("cells") or []:
        measured = by_id.get(cell["id"]) or {}
        metric = measured.get("metric")
        hand = float(cell["metric"])
        floor = hand * fraction
        gate = bool(cell.get("gate"))
        suspect_high = (
            metric is not None and float(metric) > hand * 1.15
        )
        ok = metric is not None and float(metric) >= floor and not suspect_high
        if gate and not ok:
            failed = True
        reason = measured.get("wall_reason")
        if metric is None and not reason:
            reason = "no metric and no skip reason was recorded"
        rows.append({
            "id": cell["id"],
            "format": cell["format"],
            "hand_metric": hand,
            "metric": metric,
            "metric_unit": cell.get("metric_unit"),
            "floor": floor,
            "gate": gate,
            "ok": ok,
            "suspect_high": suspect_high,
            "status": "suspect-high" if suspect_high else measured.get("status"),
            "wall_reason": reason,
            "a_dtype": measured.get("a_dtype"),
            "blas_backend": measured.get("blas_backend"),
            "compute_path": measured.get("compute_path"),
            "hipblaslt_workspace_kib": measured.get("hipblaslt_workspace_kib"),
            "a_stride": measured.get("a_stride"),
            "b_stride": measured.get("b_stride"),
            "a_view": measured.get("a_view"),
            "b_view": measured.get("b_view"),
            "timing_sync": measured.get("timing_sync"),
            "flop_count": measured.get("flop_count"),
            "sclk_mhz": measured.get("sclk_mhz"),
        })
    return {
        "ok": not failed,
        "cells": rows,
        "provenance": reference.get("provenance"),
        "fail_below_fraction": fraction,
        "tolerance": reference.get("tolerance") or (
            "A gated cell fails when the engine metric is below "
            f"{fraction:.0%} of the hand number."),
        "suspect_high": "A cell more than 15% above the hand reference is suspect-high and does not pass.",
    }


def measure_pinned(runner, reference):
    rows = []
    for cell in reference.get("cells") or []:
        spec = {
            "id": cell["id"],
            "format": cell["format"],
            "family": "pick_atlas",
            "layout": cell.get("layout") or "NN",
            "m": cell["m"],
            "n": cell["n"],
            "k": cell["k"],
        }
        size = max(int(cell["m"]), int(cell["n"]), int(cell["k"]))
        outcome = runner.run(spec, size=size, reps=11, stage=2)
        outcome = dict(outcome)
        outcome["id"] = cell["id"]
        rows.append(outcome)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(prog="anychip census --pinned")
    parser.add_argument("--pinned", action="store_true")
    parser.add_argument("--reference", default=None)
    parser.add_argument("--measurements", default=None,
                        help="JSON list of measured cells; skips the live run")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--device-index", type=int, default=0)
    args = parser.parse_args(argv)
    reference = load_reference(args.reference)
    if args.measurements:
        measurements = json.loads(Path(args.measurements).read_text(encoding="utf-8"))
    else:
        from live_battery.blas import ensure_hipblaslt_workspace
        from live_battery.runner import TorchLiveRunner, import_torch
        ensure_hipblaslt_workspace()
        runner = TorchLiveRunner(
            torch_mod=import_torch(), device_index=args.device_index)
        if not runner.ready:
            print(runner.ready_reason or "no torch device", file=sys.stderr)
            return 2
        measurements = measure_pinned(runner, reference)
    report = compare_pinned(reference, measurements)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"pinned census ({report['provenance']})")
        print(f"tolerance: {report['tolerance']}")
        print(f"fail_below_fraction: {report['fail_below_fraction']}")
        print(f"suspect_high: {report['suspect_high']}")
        for row in report["cells"]:
            if row.get("suspect_high"):
                mark = "SUSPECT-HIGH"
            elif row["ok"]:
                mark = "ok"
            else:
                mark = "FAIL"
            reason = row.get("wall_reason") or ""
            extra = f" reason {reason}" if reason else ""
            path = row.get("compute_path") or ""
            if path:
                extra += f" op {path}"
            print(
                f"{mark} {row['id']}: hand {row['hand_metric']} "
                f"{row['metric_unit']} engine {row['metric']}{extra}"
            )
    return 0 if report["ok"] else 1
