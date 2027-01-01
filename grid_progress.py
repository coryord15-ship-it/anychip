#!/usr/bin/env python3
"""grid_progress.py - campaign progress readout for the capability grid.

The campaign (the project owner, Dec 12, 2026: "Do everything") measures every
dtype-registry type on every device, cell by cell. This script answers
"how far along is the map?" in phone-readable lines:

    9070 XT (gfx1201): 14/52 measured
    5700 XT (gfx1010): 9/52 measured
    9900X3D (cpu): 3/52 measured
    iGPU (gfx1036): 0/52 measured
    cpu+igpu9900 (combo): 0/52 measured
    CAMPAIGN: 26/260 - 10%  [##------------------]

It is a READOUT, not a tracker: every number is derived on the spot
from the same device-profile JSON files capability_table.py renders
from, loaded through capability_table.load_profile / build_table, so
validation (registry membership, status vocabulary, evidence required)
is identical and there is no second store to drift. If a number here
disagrees with capability_table.py, that is a bug in this script.

What counts as FILLED: a cell whose recorded status is a measured
verdict - native, shimmed, emulated, or absent (absent-with-reason is
a measured verdict: the probe ran and the answer was no). A cell that
is "unknown", or that the profile omits entirely (capability_table
renders those UNKNOWN, "not probed - no cell supplied"), is unfilled.

Devices: the campaign roster below names the devices the full-grid
stage is chartered to fill (stage report: discovery-9070xt-stage.md,
scope expansion Dec 12, 5:43 PM EST; the stage report was restored to
this repo Jan 1, 2027 - it had only ever lived in the project
workspace). The roster only supplies display
names and 0/52 starting lines for devices that have no profile yet;
every count comes from profiles. Any profile found for a device not on
the roster gets its own line, appended. Combo devices appear as their
own lines when a profile exists for them (and as a 0/52 roster line
until then - a combo is a device, never a substitute for its parts).

Profile discovery (no arguments): every *.json in this script's own
directory, in ./profiles/ beside it, and in the campaign goal's
hidden_files directory is tried; a file counts as a profile only if it
carries both "device" and "cells" keys. A file that looks like a
profile but fails capability_table validation is a hard error (exit
2), never silently skipped - a typo'd result must not vanish. Files
that are not profiles (dossiers, specs, winner registries, status
JSONs) are ignored. Explicit profile paths may be given as arguments,
exactly like capability_table.py.

HOW THE CAMPAIGN REFRESHES THIS READOUT (per phase drop):
  1. Promote the phase's measured cells into the device profile JSON
     (the same file capability_table.py consumes; one profile per
     device, cells keyed by registry type name, each cell carrying
     status + evidence, plus measured/error when the probe produced
     them). Probe results sitting in prose reports or box-side job
     outputs do NOT move this readout until they are promoted into a
     profile - that gap is deliberate: the profile is the record.
  2. Run:  python3 ~/workspace/amd-tools/grid_progress.py
     (add --json for the structured form).
  3. Paste the full text output into the phase drop in the stage
     report, verbatim. The readout is cheap and deterministic; if two
     drops show the same numbers, no cells were promoted between them.

Usage:
  grid_progress.py [profile.json ...] [--json]

Exit codes: 0 readout printed, 2 bad / inconsistent input
(same discipline as capability_table.py).
"""
import argparse
import glob
import json
import os
import sys

import capability_table
import dtype_registry

FILLED_STATUSES = ("native", "shimmed", "emulated", "absent")
BAR_WIDTH = 20

HERE = os.path.dirname(os.path.abspath(__file__))
GOAL_HIDDEN = os.path.expanduser(
    "~/workspace/goals/"
    "amd-tools-polish-readiness-checker-then-hipblaslt-tool/hidden_files")
DEFAULT_SCAN_DIRS = (HERE, os.path.join(HERE, "profiles"),
                     os.path.join(HERE, "chips"), GOAL_HIDDEN)

# Campaign roster: (match kind, match value, display label).
# kind "device" matches the profile's device id exactly; kind "cpu"
# matches any cpu-kind profile whose device id has no '+' (a combo);
# kind "combo" matches a profile whose device id contains '+'.
ROSTER = (
    ("device", "gfx1201", "9070 XT (gfx1201)"),
    ("device", "gfx1010", "5700 XT (gfx1010)"),
    ("cpu", None, "9900X3D (cpu)"),
    ("device", "gfx1036", "iGPU (gfx1036)"),
    ("combo", None, "cpu+igpu9900 (combo)"),
)


def looks_like_profile(path):
    """True if the JSON file carries both profile marker keys."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return False
    return isinstance(data, dict) and "device" in data and "cells" in data


def discover_profiles(scan_dirs=DEFAULT_SCAN_DIRS):
    """Find candidate profile files in the campaign locations."""
    found = []
    for d in scan_dirs:
        for path in sorted(glob.glob(os.path.join(d, "*.json"))):
            if looks_like_profile(path):
                found.append(path)
        for path in sorted(glob.glob(os.path.join(d, "*", "*", "profile.json"))):
            if looks_like_profile(path):
                found.append(path)
    return found


def roster_label(prof, used):
    """Return (label, roster_index or None) for a loaded profile."""
    device = prof["device"]
    for idx, (kind, value, label) in enumerate(ROSTER):
        if idx in used:
            continue
        if kind == "device" and device == value:
            return label, idx
        if kind == "cpu" and prof["kind"] == "cpu" and "+" not in device:
            return label, idx
        if kind == "combo" and "+" in device:
            return label, idx
    detail = prof.get("detail", "")
    label = f"{device} ({detail})" if detail else device
    return label, None


def progress_rows(profiles, registry):
    """Build per-device progress rows from loaded profiles.

    Counts come from capability_table.build_table's own summary, so a
    type a profile omits counts as unknown/unfilled exactly the way
    the rendered table shows it.
    """
    total = len(registry["types"])
    if profiles:
        table = capability_table.build_table(profiles, registry)
        summary = table["summary"]
    else:
        summary = {}
    used = set()
    rows = []
    for prof in profiles:
        label, idx = roster_label(prof, used)
        if idx is not None:
            used.add(idx)
        counts = summary[prof["device"]]["counts"]
        filled = sum(counts[s] for s in FILLED_STATUSES)
        rows.append({
            "device": prof["device"],
            "label": label,
            "kind": prof["kind"],
            "measured": filled,
            "total": total,
            "by_status": counts,
            "has_profile": True,
            "_roster_idx": idx,
        })
    # Roster devices with no profile yet: honest 0/total starting lines.
    for idx, (kind, value, label) in enumerate(ROSTER):
        if idx in used:
            continue
        if kind == "combo" and any(r["has_profile"] and "+" in r["device"]
                                   for r in rows):
            continue
        rows.append({
            "device": value if value else
                      ("cpu+igpu9900" if kind == "combo" else "cpu"),
            "label": label,
            "kind": ("gpu" if kind == "device" else kind),
            "measured": 0,
            "total": total,
            "by_status": {s: 0 for s in capability_table.STATUSES},
            "has_profile": False,
            "_roster_idx": idx,
        })
    rows.sort(key=lambda r: (r["_roster_idx"] is None,
                             r["_roster_idx"] if r["_roster_idx"] is not None
                             else 0,
                             r["label"]))
    for r in rows:
        del r["_roster_idx"]
    return rows


def render_text(rows):
    out = []
    for r in rows:
        out.append(f"{r['label']}: {r['measured']}/{r['total']} measured")
    filled = sum(r["measured"] for r in rows)
    total = sum(r["total"] for r in rows)
    pct = round(100 * filled / total) if total else 0
    bar_filled = round(BAR_WIDTH * filled / total) if total else 0
    bar = "#" * bar_filled + "-" * (BAR_WIDTH - bar_filled)
    out.append(f"CAMPAIGN: {filled}/{total} - {pct}%  [{bar}]")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profiles", nargs="*")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        registry = dtype_registry.load_registry()
        paths = args.profiles if args.profiles else discover_profiles()
        profiles = [capability_table.load_profile(p, registry)
                    for p in paths]
        rows = progress_rows(profiles, registry)
    except ValueError as e:
        print(f"grid_progress: {e}", file=sys.stderr)
        return 2
    if args.json:
        filled = sum(r["measured"] for r in rows)
        total = sum(r["total"] for r in rows)
        print(json.dumps({
            "devices": rows,
            "campaign": {
                "measured": filled,
                "total": total,
                "percent": round(100 * filled / total) if total else 0,
            },
        }, indent=2, sort_keys=True))
    else:
        sys.stdout.write(render_text(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
