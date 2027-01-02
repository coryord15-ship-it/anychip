"""CLI for `anychip deps check|install|docs`."""
from __future__ import annotations

import argparse
import json
import sys

from dependencies.check import check_deps, format_check
from dependencies.docs import render_dependencies_md, write_dependencies_md
from dependencies.install import plan_install
from dependencies.load import validate_manifest
from driver.safety import SafetyError


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="anychip deps",
        description="C6 dependency manifest: check, gap-only install, docs")
    sub = ap.add_subparsers(dest="cmd")

    ck = sub.add_parser("check", help="presence + version check")
    ck.add_argument("--json", action="store_true")
    ck.add_argument("--fixture", default=None)
    ck.add_argument("--root", default=None)
    ck.add_argument("--lane", default="pinned", choices=("pinned", "latest"))
    ck.add_argument("--container", action="store_true")
    ck.add_argument("--strict", action="store_true",
                    help="exit 1 when the pinned lane has missing/wrong-version entries")
    ck.add_argument("--python", default=None,
                    help="interpreter used for Python-package checks")

    inst = sub.add_parser("install", help="gap-only install; dry-run default")
    inst.add_argument("--json", action="store_true")
    inst.add_argument("--fixture", default=None)
    inst.add_argument("--root", default=None)
    inst.add_argument("--dry-run", action="store_true", default=True)
    inst.add_argument("--live", action="store_true")

    docs = sub.add_parser("docs", help="print or write DEPENDENCIES.md")
    docs.add_argument("--write", action="store_true")
    docs.add_argument("--root", default=None)

    dock = sub.add_parser("docker", help="generate Dockerfiles from the manifest")
    dock.add_argument("--write", action="store_true")
    dock.add_argument("--lane", default="pinned", choices=("pinned", "latest"))
    dock.add_argument("--root", default=None)

    val = sub.add_parser("validate", help="validate the manifest schema")
    val.add_argument("--json", action="store_true")
    val.add_argument("--root", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "check":
        try:
            report = check_deps(
                root=args.root, fixture=args.fixture,
                lane=args.lane, container=bool(args.container),
                python=args.python)
        except (ValueError, OSError) as exc:
            print(f"anychip deps check: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True, default=str))
        else:
            sys.stdout.write(format_check(report))
        if args.strict and not report.get("pinned_lane_ok"):
            return 1
        return 0
    if args.cmd == "install":
        try:
            plan = plan_install(
                root=args.root, fixture=args.fixture,
                live=bool(args.live),
                dry_run=False if args.live else True)
        except (SafetyError, ValueError, OSError) as exc:
            print(f"anychip deps install: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(plan, indent=2, sort_keys=True, default=str))
        else:
            mode = "dry-run" if plan.get("dry_run") else "live"
            print(f"AnyChip deps install ({mode})")
            print(plan.get("note"))
            for row in plan.get("skipped") or []:
                print(f"  skip {row['id']}: {row['reason']}")
            for row in plan.get("actions") or []:
                print(f"  gap {row['id']}: {row['status']}")
                for step in row.get("steps") or []:
                    print(f"    - {step}")
        return 0
    if args.cmd == "docs":
        if args.write:
            path = write_dependencies_md(root=args.root)
            print(f"wrote {path}")
        else:
            sys.stdout.write(render_dependencies_md(root=args.root))
        return 0
    if args.cmd == "docker":
        from dependencies.docker_gen import render_dockerfile, write_dockerfiles
        if args.write:
            written = write_dockerfiles(root=args.root)
            print("wrote " + ", ".join(written))
        else:
            sys.stdout.write(render_dockerfile(args.lane, root=args.root))
        return 0
    if args.cmd == "validate":
        from dependencies.load import load_json, manifest_path
        data = load_json(manifest_path(args.root))
        problems = validate_manifest(data)
        if args.json:
            print(json.dumps({"ok": not problems, "problems": problems},
                             indent=2, sort_keys=True))
        elif problems:
            print("deps manifest invalid:")
            for item in problems:
                print(f"  - {item}")
        else:
            print("deps manifest valid")
        return 0 if not problems else 1
    ap.print_help()
    return 2
