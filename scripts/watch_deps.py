#!/usr/bin/env python3
"""Scheduled C6 latest-lane watcher. Never touches the pinned lane."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dependencies.docs import write_dependencies_md  # noqa: E402
from dependencies.load import manifest_path  # noqa: E402
from dependencies.watch import WATCH_TITLE, watch_latest  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fixture", default=None)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--write", action="store_true",
                    help="write latest-lane bumps into the manifest")
    ap.add_argument("--checked", default=None)
    args = ap.parse_args(argv)
    fixture = None
    if args.fixture:
        fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    from datetime import datetime, timezone
    checked = args.checked or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    report = watch_latest(
        fixture=fixture, live=bool(args.live), checked=checked)
    if args.write and report.get("proposed_manifest"):
        path = manifest_path()
        path.write_text(
            json.dumps(report["proposed_manifest"], indent=2) + "\n",
            encoding="utf-8")
        write_dependencies_md()
        report["wrote"] = str(path)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        print(f"{WATCH_TITLE}: {report.get('action')}")
        for bump in report.get("bumps") or []:
            print(f"  {bump['id']}: {bump.get('from')} -> {bump.get('to')}")
        if report.get("existing_open"):
            print("  existing open watch PR/issue; skip duplicate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
