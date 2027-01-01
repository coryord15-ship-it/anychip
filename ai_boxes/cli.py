"""CLI: anychip ai-boxes list|harness|report|live|community."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ai_boxes.boxes import BOXES, all_boxes
from ai_boxes.community import community_plan, render_markdown as community_md
from ai_boxes.families import FAMILIES, FAMILY_TITLES
from ai_boxes.harness import run_all_fixtures, run_harness
from ai_boxes.report import all_report_cards, render_html, render_markdown, report_card
from ai_boxes.scheduler import cell_counts


def cmd_list(args):
    counts = cell_counts()
    payload = {
        "families": [
            {"id": family, "title": FAMILY_TITLES[family]}
            for family in FAMILIES
        ],
        "boxes": [{"id": box["id"], "title": box["title"]} for box in all_boxes()],
        "n_cells": counts["n_cells"],
        "verification": "UNVERIFIED",
        "blocked_is_not_a_status": True,
        "kernel_vs_workload": "kernel TF/TOPS stay separate from tok/s",
    }
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    print("Phase 11 AI-box families")
    for family in FAMILIES:
        print(f"  {family}: {FAMILY_TITLES[family]}")
    print("boxes:")
    for box in all_boxes():
        print(f"  {box['id']}: {box['title']}")
    print(f"scheduler catalog ai-boxes: {counts['n_cells']} cells")
    print("BLOCKED is not a status. Every row stays UNVERIFIED until a live run.")
    return 0


def cmd_harness(args):
    if args.family == "all":
        rows = run_all_fixtures(box=args.box)
    else:
        rows = [run_harness(args.family, box=args.box)]
    blob = json.dumps(rows if args.family == "all" else rows[0],
                      indent=2, sort_keys=True)
    if "BLOCKED" in blob:
        print("BLOCKED leaked", file=sys.stderr)
        return 2
    print(blob)
    return 0


def cmd_report(args):
    if args.box == "all":
        cards = all_report_cards()
    else:
        cards = [report_card(args.box)]
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for card in cards:
        md = "\n".join(render_markdown(card))
        html = "\n".join(render_html(card))
        if "BLOCKED" in md or "BLOCKED" in html:
            print("unavailable-path status leaked", file=sys.stderr)
            return 2
        if out:
            stem = card["box"]
            (out / f"{stem}.md").write_text(md, encoding="utf-8")
            (out / f"{stem}.html").write_text(html, encoding="utf-8")
        elif args.json:
            print(json.dumps(card, indent=2, sort_keys=True))
        else:
            sys.stdout.write(md)
    if out:
        print(f"wrote AI-box report cards under {out}")
    return 0


def cmd_live(args):
    payload = {
        "live": False,
        "dry_run": True,
        "family": args.family,
        "box": args.box,
        "recorded": False,
        "verification": "UNVERIFIED",
        "note": "Live AI-box runs are the owner's step. CI has no AI box.",
        "live_md": "ai_boxes/LIVE.md",
        "kernel_vs_workload": "kernel TF/TOPS stay separate from tok/s",
    }
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    print("Live AI-box runs are the owner's step. CI has no AI box.")
    print(f"family: {args.family}")
    print(f"box: {args.box}")
    print("See ai_boxes/LIVE.md for per-box commands.")
    print("This invocation records no measurements. Rows stay UNVERIFIED.")
    return 0


def cmd_community(args):
    plan = community_plan()
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        sys.stdout.write(community_md(plan))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anychip ai-boxes")
    sub = ap.add_subparsers(dest="command")

    ls = sub.add_parser("list", help="list Phase 11 families and boxes")
    ls.add_argument("--json", action="store_true")

    h = sub.add_parser("harness", help="CPU fixture harness")
    h.add_argument("--family", default="all")
    h.add_argument("--box", default="strix-halo", choices=BOXES)
    h.add_argument("--json", action="store_true")

    rp = sub.add_parser("report", help="AI-box report card from fixture data")
    rp.add_argument("--box", default="all")
    rp.add_argument("--out", default=None)
    rp.add_argument("--json", action="store_true")

    lv = sub.add_parser("live", help="print live-run reminder; records nothing")
    lv.add_argument("--family", default="all")
    lv.add_argument("--box", default="strix-halo")
    lv.add_argument("--out", default=None)
    lv.add_argument("--json", action="store_true")

    cm = sub.add_parser("community", help="Phase 10 signing / matrix path")
    cm.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if args.command == "list":
        return cmd_list(args)
    if args.command == "harness":
        return cmd_harness(args)
    if args.command == "report":
        return cmd_report(args)
    if args.command == "live":
        return cmd_live(args)
    if args.command == "community":
        return cmd_community(args)
    ap.print_help()
    return 2
