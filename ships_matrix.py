#!/usr/bin/env python3
"""ships_matrix.py - build a ships-matrix from gfx_target_check2 JSON reports.

Takes one or more checker v2 `--json` reports (one per gfx target) and
renders a single layer x target matrix (Markdown, or JSON with --json).

Strict on purpose -- a matrix that silently papers over bad input is
worse than no matrix:
  * every report must carry target / rocm_version / mode / build_ship /
    runtime and a non-empty layers list with statuses in
    {pass, fail, unknown};
  * duplicate targets are refused (two runs of the same target may
    legitimately differ -- staging vs stock -- and merging them would
    blur found/staged/verified; label them as separate documents);
  * all reports must share the exact same layer name set, in the same
    order, or the run is refused (a layer present for one target and
    missing for another is a checker-version skew, not a result);
  * UNKNOWN renders as UNKNOWN -- never folded into PASS or FAIL.

Stdlib only. Usage:
  ships_matrix.py report-gfx1010.json report-gfx1201.json [...] \
      [--title TEXT] [--note TEXT] [--json]

Exit codes: 0 matrix rendered, 2 bad / inconsistent input.
"""
import argparse
import json
import os
import sys

STATUSES = ("pass", "fail", "unknown")
CELL = {"pass": "PASS", "fail": "FAIL", "unknown": "UNKNOWN"}


def load_report(path):
    if not os.path.isfile(path):
        raise ValueError(f"no such report file: {path}")
    try:
        rep = json.load(open(path))
    except Exception as e:
        raise ValueError(f"{path}: not valid JSON ({e})")
    for key in ("target", "rocm_version", "mode", "build_ship", "runtime", "layers"):
        if key not in rep:
            raise ValueError(f"{path}: report missing key {key!r}")
    if not isinstance(rep["layers"], list) or not rep["layers"]:
        raise ValueError(f"{path}: layers must be a non-empty list")
    seen = set()
    for lay in rep["layers"]:
        for key in ("name", "group", "status", "evidence"):
            if key not in lay:
                raise ValueError(f"{path}: layer missing key {key!r}: {lay!r}")
        if lay["status"] not in STATUSES:
            raise ValueError(f"{path}: layer {lay['name']!r} has bad status {lay['status']!r}")
        if lay["name"] in seen:
            raise ValueError(f"{path}: duplicate layer {lay['name']!r} inside one report")
        seen.add(lay["name"])
    return rep


def build_matrix(reports):
    """Validate a list of checker reports and return the matrix dict."""
    if not reports:
        raise ValueError("no reports given")
    targets = [r["target"] for r in reports]
    dupes = sorted({t for t in targets if targets.count(t) > 1})
    if dupes:
        raise ValueError(f"duplicate target report(s): {', '.join(dupes)} "
                         "(stock vs staging runs of one target must not be merged)")
    order = [lay["name"] for lay in reports[0]["layers"]]
    groups = {lay["name"]: lay["group"] for lay in reports[0]["layers"]}
    for rep in reports[1:]:
        names = [lay["name"] for lay in rep["layers"]]
        if names != order:
            raise ValueError(
                f"layer set/order mismatch for {rep['target']}: {names} != {order} "
                "(checker-version skew is not a result)")
    rows = []
    for name in order:
        cells = {}
        for rep in reports:
            lay = next(l for l in rep["layers"] if l["name"] == name)
            cells[rep["target"]] = lay["status"]
        rows.append({"layer": name, "group": groups[name], "cells": cells})
    return {
        "targets": targets,
        "rocm_versions": {r["target"]: r["rocm_version"] for r in reports},
        "modes": {r["target"]: r["mode"] for r in reports},
        "tree_commits": {r["target"]: r.get("tree_commit") for r in reports},
        "rows": rows,
        "build_ship": {r["target"]: r["build_ship"] for r in reports},
        "runtime": {r["target"]: r["runtime"] for r in reports},
        "failing_layers": {
            r["target"]: [l["name"] for l in r["layers"] if l["status"] == "fail"]
            for r in reports},
    }


def render_markdown(matrix, title="Ships matrix", notes=None):
    tgts = matrix["targets"]
    out = [f"# {title}", ""]
    for note in (notes or []):
        out.append(note)
    if notes:
        out.append("")
    out.append("ROCm per target: " + ", ".join(
        f"{t} = {matrix['rocm_versions'][t]}" for t in tgts))
    out.append("")
    out.append("| Layer | Group | " + " | ".join(tgts) + " |")
    out.append("|---|---|" + "---|" * len(tgts))
    for row in matrix["rows"]:
        out.append(f"| {row['layer']} | {row['group']} | "
                   + " | ".join(CELL[row["cells"][t]] for t in tgts) + " |")
    out.append(f"| **build/ship verdict** | — | "
               + " | ".join(matrix["build_ship"][t] for t in tgts) + " |")
    out.append(f"| **runtime** | — | "
               + " | ".join(matrix["runtime"][t] for t in tgts) + " |")
    out.append("")
    for t in tgts:
        failing = matrix["failing_layers"][t]
        out.append(f"- {t}: " + (f"failing layers: {', '.join(failing)}"
                                  if failing else "no failing layers"))
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render a ships-matrix from checker v2 JSON reports.")
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--title", default="Ships matrix")
    ap.add_argument("--note", action="append", default=[])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", default=None, help="write to this file instead of stdout")
    a = ap.parse_args(argv)
    try:
        matrix = build_matrix([load_report(p) for p in a.reports])
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = (json.dumps(matrix, indent=1, sort_keys=True) if a.json
            else render_markdown(matrix, title=a.title, notes=a.note))
    if a.out:
        open(a.out, "w").write(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
