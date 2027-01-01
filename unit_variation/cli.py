"""CLI for Phase 9 samples, stats, and read-only census.

Usage:
  python3 -m unit_variation list
  python3 -m unit_variation stats --fixture PATH
  python3 -m unit_variation census --device gfx1201 --fixture PATH
  python3 -m unit_variation smoke --device gfx1201 --out /tmp/phase9-smoke
  python3 -m unit_variation live --device gfx1201 --out samples/records
  anychip samples list
  anychip census --device gfx1201
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from unit_variation.census import census_device, score_census_fixture
from unit_variation.common import (
    LIVE_COMMANDS,
    READ_ONLY_RULE,
    STANDING_RULE,
    load_sample_set,
    read_json,
    sku_id_for_device,
)
from unit_variation.live_run import run_live
from unit_variation.schema import sanitize_sample, validate_sample_set
from unit_variation.stats import summarize_samples


def format_list():
    lines = [
        "AnyChip Phase 9 unit variation and enabled-unit census",
        "",
        READ_ONLY_RULE,
        STANDING_RULE,
        "",
        "Live commands (owner rig):",
    ]
    for sku, cmd in LIVE_COMMANDS.items():
        lines.append(f"  {sku}: {cmd}")
    lines.append("")
    lines.append("BLOCKED is not a status. Raw serials are never stored.")
    lines.append(
        "Community samples may be submitted unsigned; Phase 10 signs "
        "the enclosing bundle with Ed25519.")
    return "\n".join(lines) + "\n"


def cmd_list(args):
    if args.json:
        print(json.dumps({
            "live_commands": LIVE_COMMANDS,
            "read_only": True,
            "standing_rule": STANDING_RULE,
        }, indent=2, sort_keys=True))
    else:
        sys.stdout.write(format_list())
    return 0


def cmd_stats(args):
    if args.fixture:
        payload = read_json(args.fixture)
        samples = payload.get("samples") or payload
        sku = payload.get("sku_id") if isinstance(payload, dict) else None
    else:
        sku = sku_id_for_device(args.device)
        payload = load_sample_set(sku, path=args.path)
        if payload is None:
            print("no sample records on disk", file=sys.stderr)
            return 1
        samples = payload.get("samples") or []
    rec = summarize_samples(
        samples, sku_id=sku, include_community=args.include_community)
    print(json.dumps(rec, indent=2, sort_keys=True, default=str))
    return 0


def cmd_census(args):
    if args.fixture:
        fixture_path = Path(args.fixture)
        payload = read_json(fixture_path)
        rec = score_census_fixture(payload, base_dir=fixture_path.parent)
    else:
        rec = census_device(args.device, live=True)
    print(json.dumps(rec, indent=2, sort_keys=True, default=str))
    return 0


def cmd_validate(args):
    payload = read_json(args.fixture)
    if "samples" in payload:
        problems = validate_sample_set(payload)
        if problems:
            if getattr(args, "json", False):
                print(json.dumps({"ok": False, "problems": problems},
                                 indent=2, sort_keys=True))
            else:
                print("\n".join(problems), file=sys.stderr)
            return 1
        if getattr(args, "json", False):
            print(json.dumps({"ok": True}, indent=2, sort_keys=True))
        else:
            print("ok")
        return 0
    sample = sanitize_sample(payload)
    print(json.dumps(sample, indent=2, sort_keys=True, default=str))
    return 0


def cmd_live(args, *, smoke=False):
    if getattr(args, "dry_run", False) or getattr(args, "system", False) or getattr(
            args, "device_class", None) or getattr(args, "fixtures", None):
        from inventory.collect import collect_inventory
        from inventory.run import plan_runs
        from inventory.select import resolve_selection
        inventory = collect_inventory(fixtures=getattr(args, "fixtures", None))
        selection = resolve_selection(
            inventory, device=None if getattr(args, "system", False) else args.device,
            device_class=getattr(args, "device_class", None),
            system=getattr(args, "system", False))
        plan = plan_runs(inventory, selection, dry_run=True)
        print(json.dumps(plan, indent=2, sort_keys=True, default=str))
        return 0
    bundle = run_live(args.device, out_dir=args.out, smoke=smoke)
    if args.json or not args.out:
        print(json.dumps(bundle, indent=2, sort_keys=True, default=str))
    else:
        print(f"wrote {bundle.get('written')}")
        census = bundle.get("census") or {}
        print(f"  census: {census.get('status')} "
              f"reader={census.get('reader_used')}")
    return 0


def cmd_records(args):
    sku = sku_id_for_device(args.device)
    data = load_sample_set(sku, path=args.path)
    if data is None:
        print("no records on disk; rows stay UNVERIFIED", file=sys.stderr)
        return 1
    print(json.dumps(data, indent=2, sort_keys=True, default=str))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="unit_variation",
        description="Phase 9 unit variation and enabled-unit census")
    sub = ap.add_subparsers(dest="command")

    ls = sub.add_parser("list", help="list live commands and standing rule")
    ls.add_argument("--json", action="store_true")

    st = sub.add_parser("stats", help="same-SKU sample statistics")
    st.add_argument("--device", default="gfx1201")
    st.add_argument("--fixture", default=None)
    st.add_argument("--path", default=None)
    st.add_argument("--include-community", action="store_true")
    st.add_argument("--json", action="store_true")

    ce = sub.add_parser("census", help="read-only enabled-unit census")
    ce.add_argument("--device", default="gfx1201")
    ce.add_argument("--fixture", default=None)
    ce.add_argument("--json", action="store_true")

    va = sub.add_parser("validate", help="validate a sample or sample set")
    va.add_argument("--fixture", required=True)
    va.add_argument("--json", action="store_true")

    sm = sub.add_parser("smoke", help="read-only host census (CI)")
    sm.add_argument("--device", default="gfx1201")
    sm.add_argument("--out", default=None)
    sm.add_argument("--json", action="store_true")

    lv = sub.add_parser("live", help="owner-rig read-only sample + census")
    lv.add_argument("--device", default="gfx1201")
    lv.add_argument("--class", dest="device_class", default=None)
    lv.add_argument("--system", action="store_true")
    lv.add_argument("--fixtures", default=None)
    lv.add_argument("--dry-run", action="store_true")
    lv.add_argument("--out", default=None)
    lv.add_argument("--json", action="store_true")

    rd = sub.add_parser("records", help="print recorded sample JSON")
    rd.add_argument("--device", default="gfx1201")
    rd.add_argument("--path", default=None)
    rd.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if args.command == "list":
        return cmd_list(args)
    if args.command == "stats":
        return cmd_stats(args)
    if args.command == "census":
        return cmd_census(args)
    if args.command == "validate":
        return cmd_validate(args)
    if args.command == "smoke":
        return cmd_live(args, smoke=True)
    if args.command == "live":
        return cmd_live(args, smoke=False)
    if args.command == "records":
        return cmd_records(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
