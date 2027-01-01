"""Shared record, scoring, and fixture helpers for GPU probe families."""
from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

FAMILIES = (
    "graphics_pipeline",
    "frame_time",
    "ray_tracing",
    "video_codec",
    "fp64_math",
    "memory_model",
)
FAMILY_TITLES = {
    "graphics_pipeline": "Graphics pipeline",
    "frame_time": "Frame-time consistency",
    "ray_tracing": "Ray tracing throughput",
    "video_codec": "Video encode/decode",
    "fp64_math": "FP64 / scientific math",
    "memory_model": "Memory-model litmus",
}
RESULT_STATUSES = ("ok", "wall", "crash", "hang", "timeout")
BOUNDARY_KEYS = ("device", "driver", "rocm", "clang", "shape", "date")
FIXTURE_LABEL = "FIXTURE DATA - not a real measurement"
RECORDS_DIR = "probes/records"
UNMEASURED_NOTE = (
    "No live Phase 6 probe record for this row. Left UNVERIFIED. "
    "Live run is the owner's step."
)

LIVE_COMMANDS = {
    "graphics_pipeline": (
        "python3 -m gpu_probes live --family graphics_pipeline "
        "--device gfx1201 --out probes/records"
    ),
    "frame_time": (
        "python3 -m gpu_probes live --family frame_time "
        "--device gfx1201 --out probes/records"
    ),
    "ray_tracing": (
        "python3 -m gpu_probes live --family ray_tracing "
        "--device gfx1201 --out probes/records"
    ),
    "video_codec": (
        "python3 -m gpu_probes live --family video_codec "
        "--device gfx1201 --out probes/records"
    ),
    "fp64_math": (
        "python3 -m gpu_probes live --family fp64_math "
        "--device gfx1201 --out probes/records"
    ),
    "memory_model": (
        "python3 -m gpu_probes live --family memory_model "
        "--device gfx1201 --out probes/records"
    ),
}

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


def read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def boundary(**kwargs):
    rec = {key: kwargs.get(key) for key in BOUNDARY_KEYS}
    extra = kwargs.get("extra") or {}
    rec.update(extra)
    if kwargs.get("source_record") is not None:
        rec["source_record"] = kwargs.get("source_record")
    return rec


def require_boundary(rec):
    missing = [key for key in BOUNDARY_KEYS if key not in (rec or {})]
    if missing:
        raise ValueError("boundary missing " + ", ".join(missing))
    return rec


def is_fixture_blob(data):
    if not isinstance(data, dict):
        return False
    if data.get("fixture") is True:
        return True
    label = str(data.get("label") or "")
    return "FIXTURE DATA" in label


def assert_not_blocked(obj, path="record"):
    blob = json.dumps(obj, default=str)
    if "BLOCKED" in blob:
        raise ValueError(f"BLOCKED leaked into {path}")
    status = obj.get("status") if isinstance(obj, dict) else None
    if status == "BLOCKED":
        raise ValueError(f"BLOCKED status in {path}")
    return obj


def wall_record(family, reason, *, device=None, sku_id=None, fixture=False,
                live_command=None, extra=None):
    rec = {
        "schema": 1,
        "family": family,
        "status": "wall",
        "wall_reason": reason,
        "fixture": bool(fixture),
        "label": FIXTURE_LABEL if fixture else None,
        "sku_id": sku_id,
        "device": device,
        "kind": "capability",
        "metrics": {},
        "live_command": live_command or LIVE_COMMANDS.get(family),
        "boundary": boundary(
            device=device, date=utc_date(),
            shape=family, source_record=None),
        "evidence": None,
        "note": reason,
    }
    if extra:
        rec.update(extra)
    return assert_not_blocked(rec, family)


def ok_record(family, metrics, *, device=None, sku_id=None, fixture=False,
              kind="kernel_microbench", evidence=None, note=None,
              boundary_fields=None, live_command=None, extra=None):
    rec = {
        "schema": 1,
        "family": family,
        "status": "ok",
        "wall_reason": None,
        "fixture": bool(fixture),
        "label": FIXTURE_LABEL if fixture else None,
        "sku_id": sku_id,
        "device": device,
        "kind": kind,
        "metrics": metrics or {},
        "live_command": live_command or LIVE_COMMANDS.get(family),
        "boundary": boundary_fields or boundary(
            device=device, date=utc_date(), shape=family),
        "evidence": evidence,
        "note": note,
    }
    if extra:
        rec.update(extra)
    require_boundary(rec["boundary"])
    return assert_not_blocked(rec, family)


def percentile_nearest_rank(values, pct):
    """Nearest-rank percentile. pct is 0..100. Empty input returns None.

    Rank = ceil(pct/100 * n), 1-indexed, clamped to [1, n]. This is an
    exact order statistic of the recorded samples, not an average.
    """
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    n = len(xs)
    if pct <= 0:
        return xs[0]
    if pct >= 100:
        return xs[-1]
    rank = int(math.ceil((float(pct) / 100.0) * n))
    rank = min(max(rank, 1), n)
    return xs[rank - 1]


def frame_percentiles(values):
    """p50 / p99 / p99.9 of a frame-time series. Averages are omitted."""
    xs = [float(v) for v in values]
    return {
        "n": len(xs),
        "p50": percentile_nearest_rank(xs, 50),
        "p99": percentile_nearest_rank(xs, 99),
        "p99_9": percentile_nearest_rank(xs, 99.9),
        "unit": "ms",
        "statistic": "nearest_rank_percentile",
    }


def ulp_error_f64(measured, reference):
    """ULP distance of measured vs reference in IEEE-754 binary64."""
    measured = float(measured)
    reference = float(reference)
    if math.isnan(measured) or math.isnan(reference):
        return None
    if math.isinf(measured) or math.isinf(reference):
        return 0.0 if measured == reference else None
    if measured == reference:
        return 0.0
    step = math.ulp(reference) if reference != 0.0 else math.ulp(0.0)
    if step == 0.0:
        return None
    return abs(measured - reference) / step


def parse_kv_lines(text):
    out = {}
    for line in (text or "").splitlines():
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip()
    return out


def which(name):
    from shutil import which as _which
    return _which(name)


def run_cmd(argv, timeout=60, env=None):
    import subprocess
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, env=env)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except FileNotFoundError:
        return 127, "", f"{argv[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"{argv[0]}: timeout after {timeout}s"


def records_path_for(sku_id, root=None):
    root = Path(root) if root else repo_root()
    env = os.environ.get("ANYCHIP_GPU_PROBE_RECORDS")
    if env:
        cand = Path(env)
        if cand.is_dir():
            return cand / f"{sku_id}.json"
        return cand
    return root / RECORDS_DIR / f"{sku_id}.json"


def load_records(sku_id, *, root=None, path=None):
    """Load live (or fixture) records. Missing file returns None.

    Fixture records are returned as-is and stay labelled. They are
    never treated as live measurements by the report card unless the
    caller asked for fixtures.
    """
    path = Path(path) if path else records_path_for(sku_id, root=root)
    if not path.is_file():
        return None
    data = read_json(path)
    assert_not_blocked(data, str(path))
    return data


def sku_id_for_device(device):
    needle = str(device or "").strip().lower()
    mapping = {
        "gfx1201": "rx-9070-xt",
        "rx-9070-xt": "rx-9070-xt",
        "9070xt": "rx-9070-xt",
        "gfx1010": "rx-5700-xt",
        "rx-5700-xt": "rx-5700-xt",
        "5700xt": "rx-5700-xt",
        "9900x3d": "ryzen-9-9900x3d",
        "ryzen-9-9900x3d": "ryzen-9-9900x3d",
    }
    return mapping.get(needle, needle)


_NUMBER = re.compile(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?")


def first_number(text):
    match = _NUMBER.search(text or "")
    if not match:
        return None
    raw = match.group(0)
    if "." in raw or "e" in raw.lower():
        return float(raw)
    return int(raw)
