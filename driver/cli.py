"""CLI wrappers: plan, run, submit, confirm, mcp. JSON by default."""
from __future__ import annotations

import argparse
import json
import sys

from driver.confirm import issue_human_token
from driver.handlers import call_tool
from driver.jsonio import print_json
from driver.server import serve


def _add_agent(ap):
    ap.add_argument("--agent-name", default=None)
    ap.add_argument("--agent-version", default=None)
    ap.add_argument("--json", action="store_true", default=True,
                    help="print the stable JSON schema (default)")
    ap.add_argument("--text", action="store_true",
                    help="human text instead of JSON")


def _emit(payload, args):
    if getattr(args, "text", False):
        if payload.get("ok"):
            print(json.dumps(payload.get("result"), indent=2, sort_keys=True,
                             default=str))
        else:
            print(payload.get("error") or "error", file=sys.stderr)
        return 0 if payload.get("ok") else 1
    print_json(payload)
    return 0 if payload.get("ok") else 1


def cmd_plan(argv=None):
    ap = argparse.ArgumentParser(prog="anychip plan")
    _add_agent(ap)
    ap.add_argument("--catalog", default="planned")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fixtures", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--class", dest="device_class", default=None)
    ap.add_argument("--system", action="store_true")
    args = ap.parse_args(argv)
    payload = call_tool("plan", {
        "catalog": args.catalog,
        "out": args.out,
        "seed": args.seed,
        "fixtures": args.fixtures,
        "device": args.device,
        "device_class": args.device_class,
        "system": args.system,
        "agent_name": args.agent_name,
        "agent_version": args.agent_version,
        "include_axes": True,
    })
    return _emit(payload, args)


def cmd_run(argv=None):
    ap = argparse.ArgumentParser(prog="anychip run")
    _add_agent(ap)
    ap.add_argument("--catalog", default="fake")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--live", action="store_true",
                    help="explicit live opt-in; default is dry-run")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--allow-destructive", action="store_true")
    ap.add_argument("--confirm-token", default=None)
    ap.add_argument("--fixtures", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--family", default=None)
    ap.add_argument("--quick", action="store_true",
                    help="stage-0 live pass: census and validity only")
    ap.add_argument("--max-cells", type=int, default=None)
    ap.add_argument("--formats", default=None)
    args = ap.parse_args(argv)
    payload = call_tool("run", {
        "catalog": args.catalog,
        "out": args.out,
        "seed": args.seed,
        "dry_run": True if not args.live else False,
        "live": bool(args.live),
        "plan_only": args.plan_only,
        "stop_after": args.stop_after,
        "allow_destructive": args.allow_destructive,
        "confirmation_token": args.confirm_token,
        "fixtures": args.fixtures,
        "device": args.device,
        "family": args.family,
        "quick": bool(args.quick),
        "max_cells": args.max_cells,
        "formats": args.formats,
        "agent_name": args.agent_name,
        "agent_version": args.agent_version,
    })
    return _emit(payload, args)


def cmd_submit(argv=None):
    ap = argparse.ArgumentParser(prog="anychip submit")
    _add_agent(ap)
    ap.add_argument("--out", default=None)
    ap.add_argument("--records", default=None)
    ap.add_argument("--samples", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--sku", default=None)
    ap.add_argument("--sclk", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--sign", action="store_true", default=True)
    ap.add_argument("--no-sign", action="store_true")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--label", default=None)
    args = ap.parse_args(argv)
    payload = call_tool("submit", {
        "out": args.out,
        "records": args.records,
        "samples": args.samples,
        "device": args.device,
        "sku": args.sku,
        "sclk": args.sclk,
        "key": args.key,
        "sign": False if args.no_sign else True,
        "private": args.private,
        "fixture": args.fixture,
        "label": args.label,
        "agent_name": args.agent_name,
        "agent_version": args.agent_version,
    })
    return _emit(payload, args)


def cmd_confirm(argv=None):
    ap = argparse.ArgumentParser(
        prog="anychip confirm",
        description="Print a one-time human-confirmation code to this terminal")
    ap.add_argument("--action", default="destructive",
                    choices=("destructive", "hang", "allow-destructive"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        token = issue_human_token(args.action, stream=sys.stderr)
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.json:
        # Never used by MCP. Local operator JSON still omits nothing
        # the human already saw on the terminal.
        print_json({
            "ok": True,
            "action": args.action,
            "issued": True,
            "note": "one-time code printed to the local terminal (stderr)",
        })
    else:
        print("confirmation code printed to the local terminal",
              file=sys.stderr)
    # Keep the token out of stdout so a captured pipe is less useful;
    # the human reads stderr. Tests call issue_human_token directly.
    del token
    return 0


def cmd_mcp(argv=None):
    ap = argparse.ArgumentParser(prog="anychip mcp")
    ap.add_argument("--stdio", action="store_true", default=True)
    ap.parse_args(argv)
    return serve()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: driver.cli plan|run|submit|confirm|mcp", file=sys.stderr)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "plan":
        return cmd_plan(rest)
    if cmd == "run":
        return cmd_run(rest)
    if cmd == "submit":
        return cmd_submit(rest)
    if cmd == "confirm":
        return cmd_confirm(rest)
    if cmd == "mcp":
        return cmd_mcp(rest)
    print(f"unknown driver command {cmd!r}", file=sys.stderr)
    return 2
