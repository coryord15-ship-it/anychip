"""CLI: anychip dtype-matrix list|stats|harness|live|model."""
from __future__ import annotations

import argparse
import json
import sys

from dtype_matrix.families import FAMILIES, FAMILY_TITLES
from dtype_matrix.harness import run_all_fixtures, run_harness
from dtype_matrix.scheduler import cell_counts, dtype_matrix_cells, filter_report
from dtype_matrix.strix_halo import build_model


def cmd_list(args):
    payload = {
        "families": [
            {"id": family, "title": FAMILY_TITLES[family]}
            for family in FAMILIES
        ],
        "verification": "UNVERIFIED",
        "blocked_is_not_a_status": True,
    }
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    print("Phase 13 dtype-matrix families")
    for family in FAMILIES:
        print(f"  {family}: {FAMILY_TITLES[family]}")
    print("BLOCKED is not a status. Every row stays UNVERIFIED until a live run.")
    return 0


def cmd_stats(args):
    counts = cell_counts(arch=args.device)
    filt = filter_report()
    if args.json:
        print(json.dumps({"counts": counts, "filter": filt}, indent=2, sort_keys=True))
        return 0
    print("Phase 13 dtype-matrix cell counts (applicability filter applied)")
    print(f"registry types: {counts['n_types']}")
    print(f"families: {counts['n_families']}")
    print(f"cells: {counts['n_cells']}")
    print(f"filter removed type-slots: {filt['cells_removed']}")
    print("per-family cells:")
    for family, n in counts["per_family"].items():
        print(f"  {family}: {n}")
    print("per-dtype cells:")
    for fmt, n in counts["per_dtype"].items():
        print(f"  {fmt}: {n}")
    print("UNVERIFIED until a live run.")
    return 0


def cmd_harness(args):
    if args.family == "all":
        rows = run_all_fixtures(arch=args.device)
    else:
        rows = [run_harness(args.family, fmt=args.format, arch=args.device)]
    blob = json.dumps(rows if args.family == "all" else rows[0],
                      indent=2, sort_keys=True)
    if "BLOCKED" in blob:
        print("BLOCKED leaked", file=sys.stderr)
        return 2
    print(blob)
    return 0


def cmd_live(args):
    payload = {
        "live": False,
        "dry_run": True,
        "family": args.family,
        "device": args.device,
        "recorded": False,
        "verification": "UNVERIFIED",
        "note": "Live dtype-matrix runs are the owner's step. CI has no GPU.",
        "live_md": "dtype_matrix/LIVE.md",
    }
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    print("Live dtype-matrix runs are the owner's step. CI has no GPU.")
    print(f"family: {args.family}")
    print(f"device: {args.device}")
    print("See dtype_matrix/LIVE.md for RX 9070 XT (gfx1201) and "
          "RX 5700 XT (gfx1010) commands.")
    print("This invocation records no measurements. Rows stay UNVERIFIED.")
    return 0


def cmd_model(args):
    model = build_model()
    print(json.dumps(model, indent=2, sort_keys=True))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anychip dtype-matrix")
    sub = ap.add_subparsers(dest="command")

    ls = sub.add_parser("list", help="list Phase 13 families")
    ls.add_argument("--json", action="store_true")

    st = sub.add_parser("stats", help="cell counts per family and dtype")
    st.add_argument("--device", default=None)
    st.add_argument("--json", action="store_true")

    hn = sub.add_parser("harness", help="run a CPU fixture harness")
    hn.add_argument("--family", default="all")
    hn.add_argument("--format", default="fp16")
    hn.add_argument("--device", default="gfx1201")
    hn.add_argument("--json", action="store_true")

    lv = sub.add_parser("live", help="print the live owner command; no GPU in CI")
    lv.add_argument("--family", default="all")
    lv.add_argument("--device", default="gfx1201")
    lv.add_argument("--out", default="probes/records")
    lv.add_argument("--json", action="store_true")

    md = sub.add_parser("model", help="print the Strix Halo roofline model")
    md.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    command = args.command or "list"
    if command == "list":
        return cmd_list(args)
    if command == "stats":
        return cmd_stats(args)
    if command == "harness":
        return cmd_harness(args)
    if command == "live":
        return cmd_live(args)
    if command == "model":
        return cmd_model(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
