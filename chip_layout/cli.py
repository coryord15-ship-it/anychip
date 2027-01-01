"""CLI for chip init, coverage, validate, and findings index."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from chip_layout.coverage import coverage_for_chip, format_coverage
from chip_layout.findings import generate_index, split_ledger
from chip_layout.paths import repo_root
from chip_layout.scaffold import init_chip
from chip_layout.validate import validate_tree


def cmd_chip(argv=None):
    ap = argparse.ArgumentParser(prog="anychip chip")
    sub = ap.add_subparsers(dest="chip_cmd")
    init = sub.add_parser("init", help="scaffold chips/<vendor>/<chip-id>/")
    init.add_argument("--device", default=None)
    init.add_argument("--fixtures", default=None)
    init.add_argument("--dry-run", action="store_true")
    init.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.chip_cmd != "init":
        ap.print_help()
        return 2
    try:
        result = init_chip(
            device=args.device, fixtures=args.fixtures, dry_run=args.dry_run)
    except (ValueError, KeyError) as exc:
        print(f"anychip chip init: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        print(result.get("note"))
        print(f"path: {result.get('path')}")
        print(f"chip-id: {result.get('chip_id')} unit: {result.get('unit_id')}")
        if result.get("coverage_text"):
            sys.stdout.write(result["coverage_text"])
        elif result.get("coverage"):
            sys.stdout.write(format_coverage(result["coverage"]))
    return 0


def cmd_coverage(argv=None):
    ap = argparse.ArgumentParser(prog="anychip coverage")
    ap.add_argument("chip_id")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        coverage = coverage_for_chip(args.chip_id)
    except KeyError as exc:
        print(f"anychip coverage: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(coverage, indent=2, sort_keys=True, default=str))
    else:
        sys.stdout.write(format_coverage(coverage))
    return 0


def cmd_validate(argv=None):
    from chip_layout.validate import main as validate_main
    return validate_main(argv)


def cmd_findings(argv=None):
    ap = argparse.ArgumentParser(prog="anychip findings")
    ap.add_argument("action", choices=("sync", "split"))
    args = ap.parse_args(argv)
    root = repo_root()
    if args.action == "split":
        split_ledger(root)
        print("wrote per-chip findings.json from findings-ledger.json")
        return 0
    generate_index(root)
    print("wrote findings-ledger.json from per-chip findings.json")
    return 0
