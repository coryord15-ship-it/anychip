"""Shared helpers for Phase 13 dtype-matrix records."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

FIXTURE_LABEL = "FIXTURE DATA - not a real measurement"
RESULT_STATUSES = ("ok", "wall", "crash", "hang", "timeout")
RUN_PATHS = ("native", "built", "emulated")
UNMEASURED_NOTE = (
    "No live Phase 13 dtype-matrix run for this row. Left UNVERIFIED. "
    "Live run is the owner's step."
)

ROOT_CANDIDATES = (
    Path(__file__).resolve().parent.parent,
    Path.cwd(),
)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_date():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    for cand in ROOT_CANDIDATES:
        if (cand / "specs" / "index.json").is_file():
            return cand
    return Path(__file__).resolve().parent.parent


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def assert_not_blocked(obj, path="record"):
    blob = json.dumps(obj, default=str)
    if "BLOCKED" in blob:
        raise ValueError(f"BLOCKED leaked into {path}")
    return obj


def live_command(family, arch):
    return (
        f"python3 -m dtype_matrix live --family {family} "
        f"--device {arch} --out probes/records"
    )
