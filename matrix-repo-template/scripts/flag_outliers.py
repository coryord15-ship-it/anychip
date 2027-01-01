#!/usr/bin/env python3
"""Flag outlier measurements vs other samples of the same SKU.

Outliers are for human review. This script exits 0 even when it flags
rows, unless --fail-on-flag is passed. CI must not auto-reject outliers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Relative deviation from the same-SKU median that triggers a review flag.
DEFAULT_THRESHOLD = 0.25


def _median(values):
    xs = sorted(values)
    n = len(xs)
    if n == 0:
        return None
    mid = n // 2
    if n % 2:
        return xs[mid]
    return (xs[mid - 1] + xs[mid]) / 2.0


def collect_points(bundles):
    points = []
    for bundle in bundles:
        sku_default = bundle.get("sku_id")
        for rec in bundle.get("records") or []:
            if rec.get("status") != "NATIVE":
                continue
            measured = rec.get("measured")
            if measured is None:
                continue
            points.append({
                "sku_id": rec.get("sku_id") or sku_default,
                "feature": rec.get("feature"),
                "measured": float(measured),
                "bundle_id": bundle.get("bundle_id"),
                "path": bundle.get("_path"),
            })
        for sample in bundle.get("samples") or []:
            thr = (sample.get("measurements") or {}).get("throughput") or {}
            value = thr.get("value") if isinstance(thr, dict) else None
            if value is None:
                continue
            points.append({
                "sku_id": sample.get("sku_id") or sku_default,
                "feature": "sample_throughput",
                "measured": float(value),
                "bundle_id": bundle.get("bundle_id"),
                "path": bundle.get("_path"),
            })
    return points


def flag_outliers(points, threshold=DEFAULT_THRESHOLD):
    groups = {}
    for point in points:
        key = (point.get("sku_id"), point.get("feature"))
        groups.setdefault(key, []).append(point)
    flags = []
    for key, rows in groups.items():
        if len(rows) < 2:
            continue
        median = _median([r["measured"] for r in rows])
        if median is None or median == 0:
            continue
        for row in rows:
            rel = abs(row["measured"] - median) / abs(median)
            if rel > threshold:
                flags.append({
                    "sku_id": key[0],
                    "feature": key[1],
                    "measured": row["measured"],
                    "median": median,
                    "relative_deviation": rel,
                    "threshold": threshold,
                    "bundle_id": row.get("bundle_id"),
                    "path": row.get("path"),
                    "action": "human_review",
                    "auto_reject": False,
                })
    return flags


def load_bundles(paths):
    bundles = []
    for raw in paths:
        path = Path(raw)
        if path.suffix.lower() != ".json":
            continue
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        data["_path"] = str(path)
        bundles.append(data)
    return bundles


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--fail-on-flag", action="store_true",
                    help="not used by CI; outliers stay human-review only")
    args = ap.parse_args(argv)
    flags = flag_outliers(collect_points(load_bundles(args.paths)),
                          threshold=args.threshold)
    if flags:
        print("OUTLIER flags for human review (not auto-rejected):")
        print(json.dumps(flags, indent=2, sort_keys=True))
        if args.fail_on_flag:
            return 1
        return 0
    print("no outliers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
