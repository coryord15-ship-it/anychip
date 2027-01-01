"""CLI: anychip ids resolve|collect."""
from __future__ import annotations

import argparse
import json
import sys

from ids.collectors import collect
from ids.resolve import propose_table, resolve_inventory, resolve_query, write_proposal
from inventory.collect import collect_inventory


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anychip ids")
    sub = ap.add_subparsers(dest="command")

    rs = sub.add_parser("resolve", help="look up unknown identity keys")
    rs.add_argument("--query", default=None, help="key=value[,key=value]")
    rs.add_argument("--platform", default=None)
    rs.add_argument("--offline", action="store_true", default=False)
    rs.add_argument("--live", action="store_true")
    rs.add_argument("--fixtures", default=None)
    rs.add_argument("--inventory", action="store_true")
    rs.add_argument("--inventory-fixtures", default=None)
    rs.add_argument("--propose-out", default=None)
    rs.add_argument("--json", action="store_true")

    cl = sub.add_parser("collect", help="collect identity keys")
    cl.add_argument("--platform", required=True)
    cl.add_argument("--fixtures", default=None)
    cl.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if args.command == "collect":
        report = collect(args.platform, fixtures=args.fixtures)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command != "resolve":
        ap.print_help()
        return 2

    offline = True if (args.offline or not args.live) else False
    fixtures = args.fixtures or (
        "tests/fixtures/ids" if offline else None)
    results = []
    if args.query:
        results.append(resolve_query(
            args.query, platform=args.platform, fixtures=fixtures,
            offline=offline))
    if args.inventory or args.inventory_fixtures:
        inventory = collect_inventory(fixtures=args.inventory_fixtures)
        results.extend(resolve_inventory(
            inventory, fixtures=fixtures, offline=offline))
    if not results:
        print("anychip ids resolve: pass --query or --inventory", file=sys.stderr)
        return 2
    if args.propose_out:
        proposed, added = propose_table(results)
        write_proposal(proposed, args.propose_out)
        print(f"proposed {len(added)} new row(s) -> {args.propose_out}")
        print("never auto-pushed; review as a PR diff")
    if args.json or not args.propose_out:
        print(json.dumps(results if len(results) > 1 else results[0],
                         indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
