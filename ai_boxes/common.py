"""Shared helpers for Phase 11 AI-box records."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

FIXTURE_LABEL = "FIXTURE DATA - not a real measurement"
RESULT_STATUSES = ("ok", "wall", "crash", "hang", "timeout")
RUN_PATHS = ("native", "built", "emulated")
UNMEASURED_NOTE = (
    "No live Phase 11 AI-box run for this row. Left UNVERIFIED. "
    "Live run is the owner's step."
)
KERNEL_KIND = "kernel_microbench"
WORKLOAD_KIND = "workload"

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


def live_command(family, box):
    return (
        f"python3 -m ai_boxes live --family {family} "
        f"--box {box} --out probes/records"
    )


def separate_kernel_and_workload(kernel, workload):
    """Refuse to place TF/TOPS and tok/s in one comparison."""
    kernel = dict(kernel or {})
    workload = dict(workload or {})
    kernel["kind"] = KERNEL_KIND
    workload["kind"] = WORKLOAD_KIND
    kernel_unit = str(kernel.get("unit") or "")
    work_unit = str(workload.get("unit") or "")
    if kernel_unit.lower() in ("tok/s", "tokens/s") or work_unit.upper() in (
            "TFLOPS", "TOPS", "GFLOPS", "GOPS"):
        raise ValueError(
            "kernel-bench TF/TOPS must stay separate from real-generation tok/s")
    return {"kernel": kernel, "workload": workload}
