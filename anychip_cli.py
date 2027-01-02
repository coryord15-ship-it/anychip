#!/usr/bin/env python3
"""anychip — suite CLI. Phase 1 adds `detect`. Phase 2 adds `report`.
Phase 3 adds `gaps`. Phase 4 adds `fixpack`. Phase 5 adds `regress`.
Phase 6 adds `gpu-probes`. Phase 7 adds `cpu-probe`.
Phase 8 adds `platform-probes`. Phase 9 adds `samples` and `census`.
Phase 10 adds `export`, `verify`, `import`, `keygen`, and `--private`.
System inventory adds `inventory` and `--device` / `--class` / `--system`.
Phase 12 adds `questions expand|list|stats`.
Phase 13 adds `dtype-matrix` and `ids resolve`.
Phase 11 adds `ai-boxes`.
Phase 14 adds `plan`, `run`, `submit`, `confirm`, `mcp`, and `--json`
on every command.
Phase 15 adds `compare` (cross-unit diff and best-known configs).
C6 adds `deps check|install|docs` (dependency manifest).

Existing tools keep their own entry points (anychip-doctor,
anychip-check, anychip-predict, anychip-battery). This command is the
adapter-backed device listing, the silicon report card, the
exposure-gap table, draft fix-pack generation, and stack regression
diffs.

Usage:
  anychip detect
  anychip detect --json
  anychip detect --fixtures tests/fixtures/adapters/owner-roster.json
  anychip report gfx1201
  anychip report gfx1010 --format both --out reports
  anychip gaps gfx1201
  anychip gaps gfx1201 --json --out reports
  anychip fixpack v_wmma_iu4
  anychip fixpack --list
  anychip regress --a <run> --b <run>
  anychip regress --stale
  anychip gpu-probes list
  anychip gpu-probes live --family all --device gfx1201 --out probes/records
  anychip cpu-probe --smoke --out /tmp/cpu-smoke
  anychip platform-probes list
  anychip platform-probes smoke --out /tmp/platform-smoke
  anychip samples list
  anychip census --device gfx1201
  anychip census --pinned
  anychip export --sign --out bundle.json
  anychip verify bundle.json
  anychip import bundle.json
  anychip --private export --sign --out bundle.json
  anychip inventory
  anychip inventory --fixtures tests/fixtures/inventory/owner-rig.json
  anychip inventory --device igpu --dry-run --fixtures ...
  anychip inventory --system --concurrent --dry-run --fixtures ...
  anychip questions stats
  anychip questions expand --format fp16
  anychip questions list --format fp16
  anychip dtype-matrix stats
  anychip ids resolve --offline --query pci_id=1002:13ff
  anychip ai-boxes list
  anychip ai-boxes report --box all --out /tmp/ai-box-cards
  anychip plan --catalog planned --json --out /tmp/plan
  anychip run --catalog fake --json --out /tmp/run
  anychip submit --sign --fixture --out /tmp/bundle.json --json
  anychip confirm --action destructive
  anychip mcp
  anychip compare gfx1201 --json
  anychip firsttimer --sha <SHA>
  anychip --version
  anychip --version --json
"""
from __future__ import annotations

import argparse
import json
import sys

from adapters import ADAPTER_ORDER, detect_all, load_adapters
import cpu_probe
import exposure_gaps
import gpu_probes.cli as gpu_probes_cli
import platform_probes.cli as platform_probes_cli
import regress
import report_card
import unit_variation.cli as unit_variation_cli
import trust.cli as trust_cli
import inventory.cli as inventory_cli
import questions.cli as questions_cli
import dtype_matrix.cli as dtype_matrix_cli
import ids.cli as ids_cli
import ai_boxes.cli as ai_boxes_cli
import driver.cli as driver_cli
import chip_layout.cli as chip_cli
import unit_variation.cli_compare as compare_cli
import dependencies.cli as deps_cli
from fixpacks.generate import main as fixpack_main
from trust.private import enable_private


def _detect_device_name(dev):
    name = dev.get("name")
    if name not in (None, "", "None"):
        return name
    reason = dev.get("name_unknown_reason") or "adapter did not report a device name"
    ident = dev.get("id") or dev.get("arch") or "device"
    return f"unknown ({reason}; id {ident})"


def format_detect(report):
    lines = ["AnyChip detect"]
    if report.get("fixture"):
        lines.append("source: fixture (not a live measurement)")
    else:
        lines.append("source: live adapters")
    lines.append("adapters: " + ", ".join(
        a["adapter"] for a in report.get("adapters") or []))
    lines.append("")
    for entry in report.get("adapters") or []:
        name = entry["adapter"]
        devices = entry.get("devices") or []
        walls = entry.get("walls") or []
        if devices:
            for dev in devices:
                bits = [
                    f"[{name}]",
                    _detect_device_name(dev),
                ]
                if dev.get("arch"):
                    bits.append(dev["arch"])
                if dev.get("vendor"):
                    bits.append(f"vendor={dev['vendor']}")
                if dev.get("kind"):
                    bits.append(dev["kind"])
                lines.append("  " + "  ".join(str(b) for b in bits if b))
                libs = (dev.get("identity") or {}).get("gfx1010_libraries") \
                    or dev.get("gfx1010_libraries")
                if libs and libs.get("missing"):
                    lines.append(
                        "    gfx1010 library path missing: "
                        + ", ".join(libs["missing"])
                    )
                    release = libs.get("release") or {}
                    if release.get("url"):
                        lines.append(f"    published: {release['url']}")
                    for key in libs["missing"]:
                        published = ((libs.get("libraries") or {})
                                     .get(key) or {}).get("published") or {}
                        if published.get("name"):
                            lines.append(
                                f"    {published['name']}  "
                                f"{published.get('bytes')} B  sha256 "
                                f"{published.get('sha256')}"
                            )
        if walls:
            for wall in walls:
                lines.append(f"  [{name}] wall: {wall.get('reason')}")
        if not devices and not walls:
            lines.append(f"  [{name}] no devices")
    lines.append("")
    lines.append(f"devices listed: {len(report.get('devices') or [])}")
    return "\n".join(lines) + "\n"


def cmd_detect(args):
    names = None
    if args.adapter:
        names = tuple(args.adapter)
        unknown = [n for n in names if n not in ADAPTER_ORDER]
        if unknown and not args.fixtures:
            print(f"anychip detect: unknown adapter(s): {', '.join(unknown)}",
                  file=sys.stderr)
            return 2
    report = detect_all(fixtures=args.fixtures, names=names)
    # Touch identity for listed devices so detect exercises the interface
    # without inventing sensor numbers in the listing.
    adapters = {a.name: a for a in load_adapters(
        fixtures=args.fixtures, names=names)}
    for dev in report["devices"]:
        adapter = adapters.get(dev.get("adapter"))
        if adapter is None:
            continue
        ident = adapter.read_identity(dev["id"])
        dev["identity_status"] = ident.get("status")
        if ident.get("status") == "ok":
            identity = ident.get("identity") or {}
            if identity.get("name") and not dev.get("name"):
                dev["name"] = identity["name"]
            if identity.get("arch") and not dev.get("arch"):
                dev["arch"] = identity["arch"]
            dev["identity"] = identity
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        sys.stdout.write(format_detect(report))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="anychip",
        description="AnyChip suite CLI")
    ap.add_argument("--private", action="store_true",
                    help="fully local; redact serials, hostnames, usernames")
    sub = ap.add_subparsers(dest="command")

    inv = sub.add_parser(
        "inventory",
        help="enumerate every chip; merge adapter duplicates; per-chip or system")
    inv.add_argument("--json", action="store_true")
    inv.add_argument("--out", default=None)
    inv.add_argument("--fixtures", default=None,
                     help="inventory fixture JSON labelled FIXTURE DATA")
    inv.add_argument("--diff", default=None)
    inv.add_argument("--device", default=None)
    inv.add_argument("--class", dest="device_class", default=None)
    inv.add_argument("--system", action="store_true")
    inv.add_argument("--concurrent", action="store_true")
    inv.add_argument("--dry-run", action="store_true")
    inv.add_argument("--cards", action="store_true")

    qs = sub.add_parser(
        "questions",
        help="Phase 12 question catalog: expand, list, stats")
    qs.add_argument("questions_args", nargs=argparse.REMAINDER,
                    help="expand | list | stats [--format F]")

    dm = sub.add_parser(
        "dtype-matrix",
        help="Phase 13 dtype-matrix families")
    dm.add_argument("dtype_args", nargs=argparse.REMAINDER,
                    help="list | stats | harness | live | model")

    ids_p = sub.add_parser(
        "ids",
        help="allowlisted ID resolver for unknown inventory keys")
    ids_p.add_argument("ids_args", nargs=argparse.REMAINDER,
                       help="resolve | collect")

    ab = sub.add_parser(
        "ai-boxes",
        help="Phase 11 AI-box families for Strix Halo, DGX Spark, Apple Silicon")
    ab.add_argument("aibox_args", nargs=argparse.REMAINDER,
                    help="list | harness | report | live | community")

    det = sub.add_parser("detect", help="list devices via all adapters")
    det.add_argument("--json", action="store_true",
                     help="machine-readable detect report")
    det.add_argument("--adapter", action="append", default=None,
                     help="limit to one adapter (repeatable)")
    det.add_argument("--fixtures", default=None,
                     help="load fake adapters from a JSON fixture")

    rep = sub.add_parser("report", help="silicon report card for one device")
    rep.add_argument("device", nargs="?", default=None,
                     help="gfx1201, gfx1010, 9900x3d, SKU slug, or inventory id")
    rep.add_argument("--format", default="both",
                     help="md, html, or both (default both)")
    rep.add_argument("--out", default=None,
                     help="write report files to this directory")
    rep.add_argument("--fixtures", default=None,
                     help="adapter fixture JSON (CI / no GPU)")
    rep.add_argument("--json", action="store_true",
                     help="print the report object as JSON")
    rep.add_argument("--system", action="store_true",
                     help="system summary card plus one card per inventoried chip")
    rep.add_argument("--inventory-fixtures", default=None,
                     help="inventory fixture JSON for --system cards")

    gaps = sub.add_parser(
        "gaps", help="ranked exposure-gap table for one device")
    gaps.add_argument("device", help="gfx1201, gfx1010, 9900x3d, or SKU slug")
    gaps.add_argument("--json", action="store_true",
                      help="print the gaps object as JSON")
    gaps.add_argument("--out", default="results",
                      help="directory for the JSON record (default results)")
    gaps.add_argument("--no-write", action="store_true",
                      help="print only; do not write the JSON record")
    gaps.add_argument("--update-committed", action="store_true",
                      help="maintainer: write the tracked reports/gaps file")

    fix = sub.add_parser(
        "fixpack",
        help="generate a DRAFT fix pack for one finding (never posts)")
    fix.add_argument("finding_id", nargs="?", default=None,
                     help="finding id (v_wmma_iu4, 16604, ...)")
    fix.add_argument("--list", action="store_true",
                     help="list known finding ids")
    fix.add_argument("--out", default=None,
                     help="output directory (default upstream-drafts/fixpacks/<id>)")
    fix.add_argument("--json", action="store_true",
                     help="print the pack record as JSON")

    rg = sub.add_parser(
        "regress",
        help="diff two recorded stack runs, or list STALE verdicts")
    rg.add_argument("--a", default=None, help="recorded run A (JSON or dir)")
    rg.add_argument("--b", default=None, help="recorded run B (JSON or dir)")
    rg.add_argument("--noise", type=float, default=0.05,
                    help="relative noise threshold (default 0.05)")
    rg.add_argument("--full", action="store_true",
                    help="diff full results, not only the sentinel set")
    rg.add_argument("--json", action="store_true",
                    help="print the diff object as JSON")
    rg.add_argument("--out", default=None,
                    help="write Markdown + JSON to this directory")
    rg.add_argument("--stale", action="store_true",
                    help="list verdicts/findings whose stack differs from the lock")

    gp = sub.add_parser(
        "gpu-probes",
        help="Phase 6 non-AI GPU probe families")
    gp.add_argument("gpu_args", nargs=argparse.REMAINDER,
                    help="list | score | live | records ...")

    cp = sub.add_parser(
        "cpu-probe",
        help="CPU probe families (smoke on CI; live is the owner 9900X3D step)")
    cp.add_argument("--smoke", action="store_true",
                    help="short smoke run (default)")
    cp.add_argument("--live", action="store_true",
                    help="full owner run")
    cp.add_argument("--out", default=None, help="write JSON results here")
    cp.add_argument("--json", action="store_true")
    cp.add_argument("--list-families", action="store_true")

    pp = sub.add_parser(
        "platform-probes",
        help="Phase 8 platform, power, and reliability probes")
    pp.add_argument("platform_args", nargs=argparse.REMAINDER,
                    help="list | score | smoke | live | records ...")

    smp = sub.add_parser(
        "samples",
        help="Phase 9 multi-sample unit variation")
    smp.add_argument("sample_args", nargs=argparse.REMAINDER,
                     help="list | stats | validate | smoke | live | records")

    cen = sub.add_parser(
        "census",
        help="Phase 9 read-only enabled-unit census")
    cen.add_argument("--device", default="gfx1201")
    cen.add_argument("--fixture", default=None)
    cen.add_argument("--json", action="store_true")
    cen.add_argument(
        "--pinned",
        action="store_true",
        help="rerun the owner-rig hand census and fail if more than 10%% below",
    )
    cen.add_argument("--measurements", default=None, help=argparse.SUPPRESS)
    cen.add_argument("--reference", default=None, help=argparse.SUPPRESS)
    cen.add_argument(
        "--pin-clocks", action="store_true",
        help="with --pinned, set rocm-smi perf level high and restore auto afterward")
    cen.add_argument(
        "--joe-timing", action="store_true",
        help="with --pinned, use 3 warm-ups and 7 event-timed reps")

    kg = sub.add_parser("keygen", help="generate an Ed25519 submitter key")
    kg.add_argument("--out", default=None)
    kg.add_argument("--pub", default=None)
    kg.add_argument("--json", action="store_true")

    ex = sub.add_parser("export", help="export a signed public results bundle")
    ex.add_argument("--sign", action="store_true")
    ex.add_argument("--out", default=None)
    ex.add_argument("--records", default=None)
    ex.add_argument("--samples", default=None)
    ex.add_argument("--device", default=None)
    ex.add_argument("--sku", default=None)
    ex.add_argument("--sclk", default=None)
    ex.add_argument("--key", default=None)
    ex.add_argument("--private", dest="export_private", action="store_true")
    ex.add_argument("--fixture", action="store_true")
    ex.add_argument("--label", default=None)
    ex.add_argument("--json", action="store_true")

    vf = sub.add_parser("verify", help="verify a submission bundle")
    vf.add_argument("bundle")
    vf.add_argument("--json", action="store_true")
    vf.add_argument("--allow-unsigned", action="store_true")

    im = sub.add_parser(
        "import", help="import a verified bundle into the local report card")
    im.add_argument("bundle")
    im.add_argument("--out", default=None)
    im.add_argument("--private", dest="import_private", action="store_true")
    im.add_argument("--allow-unsigned", action="store_true")
    im.add_argument("--json", action="store_true")

    pl = sub.add_parser("plan", help="scheduler dry-run plan (JSON)")
    pl.add_argument("plan_args", nargs=argparse.REMAINDER)

    rn = sub.add_parser("run", help="battery run; dry-run default (JSON)")
    rn.add_argument("run_args", nargs=argparse.REMAINDER)

    sb = sub.add_parser("submit", help="sign a local submission bundle (JSON)")
    sb.add_argument("submit_args", nargs=argparse.REMAINDER)

    cf = sub.add_parser(
        "confirm",
        help="print a one-time human-confirmation code to this terminal")
    cf.add_argument("confirm_args", nargs=argparse.REMAINDER)

    mc = sub.add_parser("mcp", help="AnyChip MCP server (stdio)")
    mc.add_argument("mcp_args", nargs=argparse.REMAINDER)

    chip = sub.add_parser("chip", help="scaffold chips/<vendor>/<chip-id>/")
    chip.add_argument("chip_args", nargs=argparse.REMAINDER,
                      help="init [--device ID] [--fixtures PATH]")

    cov = sub.add_parser("coverage", help="coverage summary for a known chip")
    cov.add_argument("chip_id")
    cov.add_argument("--json", action="store_true")

    val = sub.add_parser(
        "validate",
        help="run CI data-validate checks on chips/<vendor>/<chip-id>")
    val.add_argument("chip", nargs="?", default=None)
    val.add_argument("--base", default=None)
    val.add_argument("--json", action="store_true")

    post = sub.add_parser(
        "post",
        help="alias: anychip post --dry-run runs the same checks as validate")
    post.add_argument("--dry-run", action="store_true", default=True)
    post.add_argument("chip", nargs="?", default=None)
    post.add_argument("--json", action="store_true")

    findp = sub.add_parser("findings", help="sync generated findings indexes")
    findp.add_argument("findings_args", nargs=argparse.REMAINDER)

    cmp_p = sub.add_parser(
        "compare",
        help="Phase 15 clock-normalized comparison across units")
    cmp_p.add_argument("compare_args", nargs=argparse.REMAINDER,
                       help="<chip-id> [--json] [--write-suggestions]")

    deps = sub.add_parser(
        "deps",
        help="C6 dependency manifest: check, gap-only install, docs")
    deps.add_argument("deps_args", nargs=argparse.REMAINDER,
                      help="check | install | docs | validate")

    first = sub.add_parser(
        "firsttimer",
        help="human-launched first-timer run; writes results/first-timer")
    first.add_argument("firsttimer_args", nargs=argparse.REMAINDER,
                       help="--sha SHA --device ID --no-live --out DIR")

    soak = sub.add_parser(
        "soak",
        help="resumable full-grid soak; writes results/soak")
    soak.add_argument("soak_args", nargs=argparse.REMAINDER,
                      help="--out DIR --max-cells N --formats LIST --cycles N")

    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and set(raw) <= {"--version", "--json"} and "--version" in raw:
        from driver.metadata import anychip_version
        version = anychip_version()
        if "--json" in raw:
            print(json.dumps({"version": version}))
        else:
            print(version)
        return 0
    if raw and raw[0] in ("plan", "run", "submit", "confirm", "mcp",
                          "chip", "coverage", "validate", "post", "findings",
                          "compare", "deps", "firsttimer", "soak", "suggest"):
        cmd, rest = raw[0], raw[1:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        if cmd == "chip":
            return chip_cli.cmd_chip(rest or ["init"])
        if cmd == "coverage":
            return chip_cli.cmd_coverage(rest)
        if cmd == "validate":
            return chip_cli.cmd_validate(rest)
        if cmd == "post":
            filtered = [a for a in rest if a != "--dry-run"]
            return chip_cli.cmd_validate(filtered)
        if cmd == "findings":
            return chip_cli.cmd_findings(rest or ["sync"])
        if cmd == "compare":
            return compare_cli.main(rest)
        if cmd == "deps":
            return deps_cli.main(rest or ["check"])
        if cmd == "firsttimer":
            from anychip import firsttimer
            return firsttimer.main(rest)
        if cmd == "soak":
            from live_battery import soak as soak_cli
            return soak_cli.main(rest)
        if cmd == "suggest":
            from live_battery import suggest as suggest_cli
            return suggest_cli.main(rest)
        if cmd == "plan":
            return driver_cli.cmd_plan(rest)
        if cmd == "run":
            return driver_cli.cmd_run(rest)
        if cmd == "submit":
            return driver_cli.cmd_submit(rest)
        if cmd == "confirm":
            return driver_cli.cmd_confirm(rest)
        return driver_cli.cmd_mcp(rest)
    if raw and raw[0] in ("plan", "run", "submit", "confirm", "mcp"):
        cmd, rest = raw[0], raw[1:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        if cmd == "plan":
            return driver_cli.cmd_plan(rest)
        if cmd == "run":
            return driver_cli.cmd_run(rest)
        if cmd == "submit":
            return driver_cli.cmd_submit(rest)
        if cmd == "confirm":
            return driver_cli.cmd_confirm(rest)
        return driver_cli.cmd_mcp(rest)
    args = ap.parse_args(argv)
    if args.private:
        enable_private()
    if args.command == "inventory":
        argv_inv = []
        if args.json:
            argv_inv.append("--json")
        if args.out:
            argv_inv.extend(["--out", args.out])
        if args.fixtures:
            argv_inv.extend(["--fixtures", args.fixtures])
        if args.diff:
            argv_inv.extend(["--diff", args.diff])
        if args.device:
            argv_inv.extend(["--device", args.device])
        if args.device_class:
            argv_inv.extend(["--class", args.device_class])
        if args.system:
            argv_inv.append("--system")
        if args.concurrent:
            argv_inv.append("--concurrent")
        if args.dry_run:
            argv_inv.append("--dry-run")
        if args.cards:
            argv_inv.append("--cards")
        return inventory_cli.main(argv_inv)
    if args.command == "questions":
        rest = list(args.questions_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return questions_cli.main(rest or ["stats"])
    if args.command == "dtype-matrix":
        rest = list(args.dtype_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return dtype_matrix_cli.main(rest or ["list"])
    if args.command == "ids":
        rest = list(args.ids_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return ids_cli.main(rest or ["resolve", "--help"])
    if args.command == "detect":
        return cmd_detect(args)
    if args.command == "gaps":
        return exposure_gaps.main([
            args.device,
            "--out", args.out,
            *(["--json"] if args.json else []),
            *(["--no-write"] if args.no_write else []),
            *(["--update-committed"] if args.update_committed else []),
        ])
    if args.command == "fixpack":
        argv_fix = []
        if args.finding_id:
            argv_fix.append(args.finding_id)
        if args.list:
            argv_fix.append("--list")
        if args.out:
            argv_fix.extend(["--out", args.out])
        if args.json:
            argv_fix.append("--json")
        return fixpack_main(argv_fix)
    if args.command == "regress":
        argv_rg = []
        if args.a:
            argv_rg.extend(["--a", args.a])
        if args.b:
            argv_rg.extend(["--b", args.b])
        argv_rg.extend(["--noise", str(args.noise)])
        if args.full:
            argv_rg.append("--full")
        if args.json:
            argv_rg.append("--json")
        if args.out:
            argv_rg.extend(["--out", args.out])
        if args.stale:
            argv_rg.append("--stale")
        return regress.main(argv_rg)
    if args.command == "gpu-probes":
        rest = list(args.gpu_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return gpu_probes_cli.main(rest or ["list"])
    if args.command == "cpu-probe":
        argv_cp = []
        if args.live:
            argv_cp.append("--live")
        else:
            argv_cp.append("--smoke")
        if args.out:
            argv_cp.extend(["--out", args.out])
        if args.json:
            argv_cp.append("--json")
        if args.list_families:
            argv_cp.append("--list-families")
        return cpu_probe.main(argv_cp)
    if args.command == "platform-probes":
        rest = list(args.platform_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return platform_probes_cli.main(rest or ["list"])
    if args.command == "samples":
        rest = list(args.sample_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return unit_variation_cli.main(rest or ["list"])
    if args.command == "census" and args.pinned:
        from live_battery import pinned_census
        pinned_argv = ["--pinned"]
        if args.json:
            pinned_argv.append("--json")
        if args.measurements:
            pinned_argv.extend(["--measurements", args.measurements])
        if args.reference:
            pinned_argv.extend(["--reference", args.reference])
        if args.pin_clocks:
            pinned_argv.append("--pin-clocks")
        if args.joe_timing:
            pinned_argv.append("--joe-timing")
        return pinned_census.main(pinned_argv)
    if args.command == "census":
        argv_ce = ["census", "--device", args.device]
        if args.fixture:
            argv_ce.extend(["--fixture", args.fixture])
        if args.json:
            argv_ce.append("--json")
        return unit_variation_cli.main(argv_ce)
    if args.command == "keygen":
        argv_kg = ["keygen"]
        if args.out:
            argv_kg.extend(["--out", args.out])
        if args.pub:
            argv_kg.extend(["--pub", args.pub])
        if args.json:
            argv_kg.append("--json")
        return trust_cli.main(argv_kg)
    if args.command == "export":
        argv_ex = ["export"]
        if args.sign:
            argv_ex.append("--sign")
        if args.out:
            argv_ex.extend(["--out", args.out])
        if args.records:
            argv_ex.extend(["--records", args.records])
        if args.samples:
            argv_ex.extend(["--samples", args.samples])
        if args.device:
            argv_ex.extend(["--device", args.device])
        if args.sku:
            argv_ex.extend(["--sku", args.sku])
        if args.sclk:
            argv_ex.extend(["--sclk", str(args.sclk)])
        if args.key:
            argv_ex.extend(["--key", args.key])
        if args.private or getattr(args, "export_private", False):
            argv_ex.append("--private")
        if args.fixture:
            argv_ex.append("--fixture")
        if args.label:
            argv_ex.extend(["--label", args.label])
        if args.json:
            argv_ex.append("--json")
        return trust_cli.main(argv_ex)
    if args.command == "verify":
        argv_vf = ["verify", args.bundle]
        if args.json:
            argv_vf.append("--json")
        if args.allow_unsigned:
            argv_vf.append("--allow-unsigned")
        return trust_cli.main(argv_vf)
    if args.command == "import":
        argv_im = ["import", args.bundle]
        if args.out:
            argv_im.extend(["--out", args.out])
        if args.private or getattr(args, "import_private", False):
            argv_im.append("--private")
        if args.allow_unsigned:
            argv_im.append("--allow-unsigned")
        if args.json:
            argv_im.append("--json")
        return trust_cli.main(argv_im)
    if args.command == "plan":
        rest = list(args.plan_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return driver_cli.cmd_plan(rest)
    if args.command == "run":
        rest = list(args.run_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return driver_cli.cmd_run(rest)
    if args.command == "submit":
        rest = list(args.submit_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return driver_cli.cmd_submit(rest)
    if args.command == "confirm":
        rest = list(args.confirm_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return driver_cli.cmd_confirm(rest)
    if args.command == "mcp":
        rest = list(args.mcp_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return driver_cli.cmd_mcp(rest)
    if args.command == "ai-boxes":
        rest = list(args.aibox_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return ai_boxes_cli.main(rest or ["list"])
    if args.command == "compare":
        rest = list(args.compare_args or [])
        if rest and rest[0] == "--":
            rest = rest[1:]
        return compare_cli.main(rest)
    if args.command == "report":
        argv_rp = []
        if getattr(args, "system", False):
            argv_rp.append("--system")
            if args.inventory_fixtures:
                argv_rp.extend(["--inventory-fixtures", args.inventory_fixtures])
            elif args.fixtures:
                argv_rp.extend(["--inventory-fixtures", args.fixtures])
        elif args.device:
            argv_rp.append(args.device)
        argv_rp.extend(["--format", args.format])
        if args.out:
            argv_rp.extend(["--out", args.out])
        if args.fixtures and not getattr(args, "system", False):
            argv_rp.extend(["--fixtures", args.fixtures])
        if args.json:
            argv_rp.append("--json")
        if args.private:
            argv_rp.append("--private")
        return report_card.main(argv_rp)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
