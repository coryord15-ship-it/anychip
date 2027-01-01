#!/usr/bin/env python3
"""Validate pull-request submissions. Data only; never execute submitter code.

Checks:
- every file under submissions/ is JSON (or README)
- schema + Ed25519 signature
- duplicate detection (same result_hash already accepted)
- outlier flagging vs other samples of the same SKU (human review;
  does not auto-reject)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from verify_bundle import verify_bundle

ROOT = Path(__file__).resolve().parent
OUTLIER_RELATIVE = 0.20
EXECUTABLE_SUFFIXES = (
    ".py", ".sh", ".bash", ".exe", ".bin", ".so", ".dll", ".dylib",
    ".js", ".rb", ".pl", ".ps1", ".bat", ".cmd", ".com",
)


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def list_json(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.glob("*.json") if p.is_file())


def refuse_executable_submissions(submissions_root):
    problems = []
    root = Path(submissions_root)
    if not root.is_dir():
        return problems
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.name in ("README.md", ".gitkeep"):
            continue
        if path.suffix.lower() in EXECUTABLE_SUFFIXES:
            problems.append(f"executable submission refused: {path}")
        elif path.suffix.lower() != ".json":
            problems.append(f"non-JSON submission refused: {path}")
    return problems


def measured_points(bundle):
    points = []
    sku = bundle.get("sku_id")
    for record in bundle.get("records") or []:
        value = record.get("measured")
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        points.append({
            "sku_id": record.get("sku_id") or sku,
            "column": record.get("column") or record.get("id"),
            "kind": record.get("kind"),
            "value": number,
        })
    return points


def median(values):
    xs = sorted(values)
    n = len(xs)
    if n == 0:
        return None
    mid = n // 2
    if n % 2:
        return xs[mid]
    return 0.5 * (xs[mid - 1] + xs[mid])


def flag_outliers(incoming, accepted_points):
    flags = []
    by_key = {}
    for point in accepted_points:
        key = (point["sku_id"], point["column"], point["kind"])
        by_key.setdefault(key, []).append(point["value"])
    for point in incoming:
        key = (point["sku_id"], point["column"], point["kind"])
        peers = by_key.get(key) or []
        if len(peers) < 1:
            continue
        mid = median(peers)
        if mid is None or mid == 0:
            continue
        rel = abs(point["value"] - mid) / abs(mid)
        if rel > OUTLIER_RELATIVE:
            flags.append({
                "sku_id": point["sku_id"],
                "column": point["column"],
                "kind": point["kind"],
                "value": point["value"],
                "peer_median": mid,
                "relative_delta": rel,
                "action": "human_review",
            })
    return flags


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--incoming", default=str(ROOT / "submissions" / "incoming"))
    ap.add_argument("--accepted", default=str(ROOT / "submissions" / "accepted"))
    ap.add_argument("--fixtures", default=str(ROOT / "submissions" / "fixtures"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    problems = refuse_executable_submissions(ROOT / "submissions")
    accepted_hashes = {}
    accepted_points = []
    for directory in (args.accepted, args.fixtures):
        for path in list_json(directory):
            bundle = load_json(path)
            verdict = verify_bundle(bundle, require_signature=True)
            if not verdict["ok"]:
                problems.append(f"{path}: " + "; ".join(verdict["problems"]))
                continue
            accepted_hashes[bundle["result_hash"]] = str(path)
            accepted_points.extend(measured_points(bundle))

    incoming_dir = Path(args.incoming)
    incoming_paths = list_json(incoming_dir)
    # A pull request may also add files directly under submissions/.
    flags = []
    checked = 0
    for path in incoming_paths:
        bundle = load_json(path)
        checked += 1
        verdict = verify_bundle(bundle, require_signature=True)
        if not verdict["ok"]:
            problems.append(f"{path}: " + "; ".join(verdict["problems"]))
            continue
        result_hash = bundle.get("result_hash")
        if result_hash in accepted_hashes:
            problems.append(
                f"{path}: duplicate result_hash {result_hash} "
                f"already in {accepted_hashes[result_hash]}")
            continue
        flags.extend(flag_outliers(measured_points(bundle), accepted_points))

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    report = {
        "ok": not problems,
        "checked_incoming": checked,
        "problems": problems,
        "outlier_flags": flags,
        "outlier_policy": (
            "Outliers are flagged for human review and are not auto-rejected."
        ),
    }
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write("## Submission validation\n\n")
            if problems:
                fh.write("Problems:\n")
                for item in problems:
                    fh.write(f"- {item}\n")
            else:
                fh.write("Schema, signature, and duplicate checks passed.\n")
            if flags:
                fh.write("\nOutlier flags (human review, not auto-reject):\n")
                for flag in flags:
                    fh.write(
                        f"- {flag['sku_id']} {flag['column']} "
                        f"value={flag['value']} peer_median="
                        f"{flag['peer_median']} "
                        f"relative_delta={flag['relative_delta']}\n"
                    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        if problems:
            print("\n".join(problems), file=sys.stderr)
        if flags:
            print("outlier flags (human review, not auto-reject):")
            for flag in flags:
                print(
                    f"  {flag['sku_id']} {flag['column']} "
                    f"value={flag['value']} peer_median={flag['peer_median']}"
                )
        if not problems:
            print("ok")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
