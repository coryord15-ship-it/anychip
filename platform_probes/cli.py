"""CLI for Phase 8 platform probes.

Usage:
  python3 -m platform_probes list
  python3 -m platform_probes score --family pcie_dma --fixture PATH
  python3 -m platform_probes smoke --out /tmp/platform-smoke
  python3 -m platform_probes live --family all --device gfx1201 --out probes/records
  anychip platform-probes list
"""
from __future__ import annotations

import argparse
import json
import sys

from platform_probes.common import (
    DESTRUCTIVE_WARNING,
    FAMILIES,
    FAMILY_TITLES,
    LIVE_COMMANDS,
    load_records,
    read_json,
    sku_id_for_device,
)
from platform_probes.live_run import SCORERS, run_live
from platform_probes.scheduler import platform_probe_cells


def format_list():
    lines = ["AnyChip Phase 8 platform probe families", ""]
    for name in FAMILIES:
        lines.append(f"{name}: {FAMILY_TITLES[name]}")
        lines.append(f"  live: {LIVE_COMMANDS[name]}")
    lines.append("")
    lines.append("Scheduler catalog: platform-probes "
                 f"({len(platform_probe_cells())} cells)")
    lines.append("BLOCKED is not a status. Live numbers are not fabricated.")
    lines.append("Destructive/hang tests default off; pass --allow-destructive "
                 "only with the warning accepted.")
    return "\n".join(lines) + "\n"


def cmd_list(args):
    if args.json:
        print(json.dumps({
            "families": [
                {"id": name, "title": FAMILY_TITLES[name],
                 "live_command": LIVE_COMMANDS[name]}
                for name in FAMILIES
            ],
            "catalog_cells": len(platform_probe_cells()),
        }, indent=2, sort_keys=True))
    else:
        sys.stdout.write(format_list())
    return 0


def cmd_score(args):
    family = args.family
    if family not in SCORERS:
        print(f"unknown family {family!r}", file=sys.stderr)
        return 2
    payload = read_json(args.fixture)
    rec = SCORERS[family](payload, sku_id=payload.get("sku_id"),
                          device=payload.get("device"))
    print(json.dumps(rec, indent=2, sort_keys=True, default=str))
    return 0


def cmd_live(args, *, smoke=False):
    if getattr(args, "dry_run", False) or getattr(args, "system", False) or getattr(
            args, "device_class", None) or getattr(args, "fixtures", None):
        from inventory.collect import collect_inventory
        from inventory.run import plan_runs
        from inventory.select import resolve_selection
        inventory = collect_inventory(fixtures=getattr(args, "fixtures", None))
        selection = resolve_selection(
            inventory, device=None if args.system else args.device,
            device_class=getattr(args, "device_class", None),
            system=getattr(args, "system", False))
        plan = plan_runs(
            inventory, selection,
            concurrent=getattr(args, "concurrent", False), dry_run=True)
        print(json.dumps(plan, indent=2, sort_keys=True, default=str))
        return 0
    if args.allow_destructive:
        print(DESTRUCTIVE_WARNING, file=sys.stderr)
        from driver.safety import SafetyError, gate_destructive
        try:
            gate_destructive(
                allow_destructive=True,
                confirmation_token=getattr(args, "confirm_token", None))
        except SafetyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    bundle = run_live(
        args.family, device=args.device, out_dir=args.out,
        smoke=smoke, allow_destructive=args.allow_destructive)
    if args.json or not args.out:
        print(json.dumps(bundle, indent=2, sort_keys=True, default=str))
    else:
        print(f"wrote {bundle.get('written')}")
        for name, rec in (bundle.get("families") or {}).items():
            status = rec.get("status")
            extra = rec.get("wall_reason") or ""
            print(f"  {name}: {status} {extra}".rstrip())
    return 0


def cmd_records(args):
    sku = sku_id_for_device(args.device)
    data = load_records(sku, path=args.path)
    if data is None:
        print("no records on disk; rows stay UNVERIFIED", file=sys.stderr)
        return 1
    print(json.dumps(data, indent=2, sort_keys=True, default=str))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="platform_probes",
                                 description="Phase 8 platform probes")
    sub = ap.add_subparsers(dest="command")

    ls = sub.add_parser("list", help="list families and live commands")
    ls.add_argument("--json", action="store_true")

    sc = sub.add_parser("score", help="score a fixture or live dump")
    sc.add_argument("--family", required=True, choices=FAMILIES)
    sc.add_argument("--fixture", required=True)
    sc.add_argument("--json", action="store_true")

    sm = sub.add_parser("smoke", help="CPU-testable host census (CI)")
    sm.add_argument("--family", default="all", choices=("all",) + FAMILIES)
    sm.add_argument("--device", default="gfx1201")
    sm.add_argument("--out", default=None)
    sm.add_argument("--json", action="store_true")
    sm.add_argument("--allow-destructive", action="store_true",
                    help="opt-in hang/reset tests (default off)")
    sm.add_argument("--confirm-token", default=None,
                    help="one-time human code from `anychip confirm`")

    lv = sub.add_parser("live", help="run live probes (owner rig step)")
    lv.add_argument("--family", default="all",
                    choices=("all",) + FAMILIES)
    lv.add_argument("--device", default="gfx1201")
    lv.add_argument("--class", dest="device_class", default=None)
    lv.add_argument("--system", action="store_true")
    lv.add_argument("--concurrent", action="store_true")
    lv.add_argument("--fixtures", default=None)
    lv.add_argument("--dry-run", action="store_true")
    lv.add_argument("--out", default=None)
    lv.add_argument("--json", action="store_true")
    lv.add_argument("--allow-destructive", action="store_true",
                    help="opt-in hang/reset tests (default off)")
    lv.add_argument("--confirm-token", default=None,
                    help="one-time human code from `anychip confirm`")

    rd = sub.add_parser("records", help="print recorded probe JSON")
    rd.add_argument("--device", default="gfx1201")
    rd.add_argument("--path", default=None)
    rd.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if args.command == "list":
        return cmd_list(args)
    if args.command == "score":
        return cmd_score(args)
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
