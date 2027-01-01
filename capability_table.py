#!/usr/bin/env python3
"""capability_table.py - per-device x dtype-registry capability table.

the project owner's sequencing (Dec 12, 2026, 06:23): type-design kit first, then the
capability table. His grid notes:
  * 06:23 - the grid is per-card, not a 5700 XT rescue project: every
    card gets the full registry sweep, native AND emulation audit.
  * 06:24 - CPUs are devices in the grid too: a CPU is a first-class
    row, and the grading anchor is a measured device, not an assumed
    referee.
  * ARM CPUs are cpu-kind devices like any other CPU (Dec 12, v3
    registry): a profile for an Arm part (Neoverse, Cortex-A,
    Cortex-M) uses kind "cpu", and its cells reference the registry's
    ARM family rows (NEON / SVE / SME / Helium views) alongside the
    shared scalar types - the CPU family is not x86-only.
  * 06:02 - emulation floor law: every registry type gets an emulation
    path on any device, even if it is slow. The floor is RUNS
    CORRECTLY with error stated; speed is whatever it measures.

This module is the CPU-side aggregator for that table. It takes one
device-profile JSON per device and renders a single type x device
matrix (Markdown, or JSON with --json). A profile looks like:

  {
    "device": "gfx1010",
    "kind": "gpu",                # gpu | cpu
    "detail": "RX 5700 XT",       # free text, may be ""
    "source": "probe job 2026...",# where the cells came from
    "cells": {
      "fp16": {"status": "native", "evidence": "...",
               "measured": 5.41, "error": 0.0},
      ...
    }
  }

Cell status is one of native / shimmed / emulated / absent / unknown:
  native   - the device/library does this type directly, measured.
  shimmed  - a shim/conversion layer makes it work (e.g. BF16 shim).
  emulated - software emulation reproduces the semantics; error and
             (when measured) speed ride along on the cell.
  absent   - probed and NOT available by any of the above paths yet.
  unknown  - not probed, or the probe could not decide.

Strict on purpose, same discipline as ships_matrix.py:
  * duplicate devices are refused (two profiles of one device may
    legitimately differ - stock vs staged - and merging them would
    blur found/staged/verified);
  * a cell naming a type that is not in the published dtype registry
    (by canonical name or alias) is refused - a typo is not a result;
  * a bad status is refused; every cell must carry a non-empty
    evidence string - a claim without its source is not a cell;
  * a type a profile omits renders UNKNOWN with evidence
    "not probed - no cell supplied", never folded into ABSENT;
  * `measured` / `error`, when present, must be finite numbers; they
    are reported as supplied, never invented or rounded into a claim.

The emulation floor is reported, not applied: types whose cell is
absent/unknown are listed per device as `emulation_pending` - under
the project owner's law they are emulatable in principle, but this tool never
upgrades a cell to emulated without a measured cell saying so.

Stdlib only. Usage:
  capability_table.py profile-gfx1010.json profile-cpu.json [...]
      [--title TEXT] [--json]

Exit codes: 0 table rendered, 2 bad / inconsistent input.
"""
import argparse
import json
import math
import os
import sys

import dtype_registry

STATUSES = ("native", "shimmed", "emulated", "absent", "unknown")
CELL = {s: s.upper() for s in STATUSES}
KINDS = ("gpu", "cpu")


def load_profile(path, registry=None):
    """Load and validate one device profile; raise ValueError on any flaw."""
    if not os.path.isfile(path):
        raise ValueError(f"no such profile file: {path}")
    try:
        with open(path, encoding="utf-8") as fh:
            prof = json.load(fh)
    except Exception as e:
        raise ValueError(f"{path}: not valid JSON ({e})")
    for key in ("device", "kind", "source", "cells"):
        if key not in prof:
            raise ValueError(f"{path}: profile missing key {key!r}")
    if not isinstance(prof["device"], str) or not prof["device"]:
        raise ValueError(f"{path}: device must be a non-empty string")
    if prof["kind"] not in KINDS:
        raise ValueError(f"{path}: kind must be one of {KINDS}, got {prof['kind']!r}")
    if not isinstance(prof["source"], str) or not prof["source"]:
        raise ValueError(f"{path}: source must be a non-empty string")
    if not isinstance(prof["cells"], dict):
        raise ValueError(f"{path}: cells must be an object keyed by type name")
    if registry is None:
        registry = dtype_registry.load_registry()
    cells = {}
    for raw_name, cell in prof["cells"].items():
        entry = dtype_registry.lookup(raw_name, registry)
        if entry is None:
            raise ValueError(
                f"{path}: cell names unknown registry type {raw_name!r} "
                "(a typo is not a result)")
        name = entry["name"]
        if name in cells:
            raise ValueError(
                f"{path}: duplicate cell for type {name!r} "
                f"(via {raw_name!r} - alias and canonical name collide)")
        if not isinstance(cell, dict):
            raise ValueError(f"{path}: cell {name!r} must be an object")
        status = cell.get("status")
        if status not in STATUSES:
            raise ValueError(f"{path}: cell {name!r} has bad status {status!r}")
        evidence = cell.get("evidence")
        if not isinstance(evidence, str) or not evidence:
            raise ValueError(f"{path}: cell {name!r} must carry evidence")
        out = {"status": status, "evidence": evidence}
        for num_key in ("measured", "error"):
            if num_key in cell and cell[num_key] is not None:
                val = cell[num_key]
                if isinstance(val, bool) or not isinstance(val, (int, float)) \
                        or not math.isfinite(val):
                    raise ValueError(
                        f"{path}: cell {name!r} {num_key} must be a finite number")
                out[num_key] = val
        cells[name] = out
    return {
        "device": prof["device"],
        "kind": prof["kind"],
        "detail": prof.get("detail", ""),
        "source": prof["source"],
        "vendor": prof.get("vendor"),
        "adapter": prof.get("adapter"),
        "cells": cells,
    }


def build_table(profiles, registry=None):
    """Validate a list of loaded profiles and return the table dict.

    Every registry type appears as a row, in registry order. A type a
    profile omits becomes an unknown cell, never an absent one.
    """
    if not profiles:
        raise ValueError("no profiles given")
    devices = [p["device"] for p in profiles]
    dupes = sorted({d for d in devices if devices.count(d) > 1})
    if dupes:
        raise ValueError(
            f"duplicate device profile(s): {', '.join(dupes)} "
            "(stock vs staged runs of one device must not be merged)")
    if registry is None:
        registry = dtype_registry.load_registry()
    type_names = [e["name"] for e in registry["types"]]
    rows = []
    for name in type_names:
        cells = {}
        for prof in profiles:
            cell = prof["cells"].get(name)
            if cell is None:
                cells[prof["device"]] = {
                    "status": "unknown",
                    "evidence": "not probed - no cell supplied",
                }
            else:
                cells[prof["device"]] = dict(cell)
        rows.append({"type": name, "cells": cells})
    summary = {}
    for prof in profiles:
        counts = {s: 0 for s in STATUSES}
        pending = []
        for row in rows:
            st = row["cells"][prof["device"]]["status"]
            counts[st] += 1
            if st in ("absent", "unknown"):
                pending.append(row["type"])
        summary[prof["device"]] = {
            "counts": counts,
            "emulation_pending": pending,
        }
    return {
        "devices": devices,
        "kinds": {p["device"]: p["kind"] for p in profiles},
        "details": {p["device"]: p["detail"] for p in profiles},
        "sources": {p["device"]: p["source"] for p in profiles},
        "types": type_names,
        "rows": rows,
        "summary": summary,
    }


def render_markdown(table, title="Capability table"):
    devs = table["devices"]
    out = [f"# {title}", ""]
    out.append("Devices: " + ", ".join(
        f"{d} ({table['kinds'][d]}"
        + (f", {table['details'][d]}" if table["details"][d] else "")
        + f"; source: {table['sources'][d]})" for d in devs))
    out.append("")
    out.append("Emulation floor (the project owner, Dec 12): every type is emulatable "
               "in principle; a cell only reads EMULATED when a measured "
               "cell says so - absent/unknown types are listed per device "
               "as emulation pending, never silently upgraded.")
    out.append("")
    out.append("| Type | " + " | ".join(devs) + " |")
    out.append("|---|" + "---|" * len(devs))
    for row in table["rows"]:
        out.append(f"| {row['type']} | " + " | ".join(
            CELL[row["cells"][d]["status"]] for d in devs) + " |")
    out.append("")
    for d in devs:
        s = table["summary"][d]
        counts = ", ".join(f"{k} {v}" for k, v in s["counts"].items() if v)
        out.append(f"- {d}: {counts}.")
        if s["emulation_pending"]:
            out.append(f"  emulation pending: {', '.join(s['emulation_pending'])}")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profiles", nargs="+")
    ap.add_argument("--title", default="Capability table")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        registry = dtype_registry.load_registry()
        profiles = [load_profile(p, registry) for p in args.profiles]
        table = build_table(profiles, registry)
    except ValueError as e:
        print(f"capability_table: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(table, indent=2, sort_keys=True))
    else:
        sys.stdout.write(render_markdown(table, title=args.title))
    return 0


if __name__ == "__main__":
    sys.exit(main())
