"""CLI for `anychip compare <chip-id>`."""
from __future__ import annotations

import argparse
import json
import sys

from unit_variation.ab_suggest import propose_experiments, write_chip_suggestions
from unit_variation.compare import compare_chip, format_compare


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="anychip compare",
        description=(
            "Clock-normalized comparison across units for one chip. "
            "Keeps every unit. Correlation is not cause."
        ),
    )
    ap.add_argument("chip_id", nargs="?", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fixture", default=None,
                    help="FIXTURE DATA bundle; never copied under chips/")
    ap.add_argument("--root", default=None)
    ap.add_argument("--write-suggestions", action="store_true",
                    help="write A/B proposals into SETTINGS-AND-SUGGESTIONS.md")
    args = ap.parse_args(argv)
    if not args.chip_id and not args.fixture:
        ap.print_help()
        return 2
    chip_id = args.chip_id or "fixture"
    try:
        report = compare_chip(
            chip_id, root=args.root, fixture=args.fixture)
    except (KeyError, ValueError, OSError) as exc:
        print(f"anychip compare: {exc}", file=sys.stderr)
        return 2
    written = None
    experiments = propose_experiments(report)
    report = dict(report)
    report["ab_experiments"] = experiments
    if args.write_suggestions:
        if args.fixture:
            print(
                "anychip compare: refusing to write fixture suggestions "
                "under chips/",
                file=sys.stderr,
            )
            return 2
        written = write_chip_suggestions(
            report.get("chip_id") or chip_id, report, root=args.root)
        report["suggestions_written"] = written
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        sys.stdout.write(format_compare(report))
        if written:
            print(f"wrote {written.get('n_experiments')} suggestions to "
                  f"{written.get('path')}")
    return 0
