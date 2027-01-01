"""Shared helpers for Phase 9 samples, stats, and census."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

FIXTURE_LABEL = "FIXTURE DATA - not a real measurement"
RESULT_STATUSES = ("ok", "wall", "crash", "timeout")
RECORDS_DIR = "samples/records"
SERIAL_HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
RAW_SERIAL_KEYS = (
    "serial",
    "serial_number",
    "serialNumber",
    "SerialNumber",
    "unique_id",
    "uniqueId",
    "asic_serial",
    "board_serial",
)
STANDING_RULE = (
    "Owner standing rule: for any chip, a function it lacks natively gets "
    "an emulation path (probe, test, build, emulate), packaged through the "
    "Phase 4 fix-pack system for the relevant upstream repo. Nothing posts "
    "without owner approval. If a census or sensor path is missing, record "
    "a wall and use a fallback reader when a legitimate read-only "
    "alternative exists."
)
READ_ONLY_RULE = (
    "Census and sensor reads are read-only. No unlocking, flashing, "
    "register writes, or voltage/clock changes."
)
UNMEASURED_NOTE = (
    "No live Phase 9 sample or census record for this row. Left UNVERIFIED. "
    "Live run is the owner's step."
)

LIVE_COMMANDS = {
    "rx-9070-xt": (
        "python3 -m unit_variation live --device gfx1201 --out samples/records"
    ),
    "rx-5700-xt": (
        "python3 -m unit_variation live --device gfx1010 --out samples/records"
    ),
    "ryzen-9-9900x3d": (
        "python3 -m unit_variation live --device 9900x3d --out samples/records"
    ),
}

ROOT_CANDIDATES = (
    Path(__file__).resolve().parent.parent,
    Path.cwd(),
)

# Read-only tools only. Any argv that writes clocks, voltage, power
# caps, or firmware is refused.
FORBIDDEN_WRITE_TOKENS = (
    "--set",
    "setpower",
    "setperf",
    "setfan",
    "setprofile",
    "overdrive",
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
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return None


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


def hash_serial(raw):
    """Return sha256:<hex> for a serial. Never returns the raw value."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if SERIAL_HASH_RE.match(text):
        return text
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return "sha256:" + digest


def looks_like_raw_serial_key(key):
    return str(key) in RAW_SERIAL_KEYS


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
        "cpu": "ryzen-9-9900x3d",
    }
    return mapping.get(needle, needle)


def records_path_for(sku_id, root=None):
    root = Path(root) if root else repo_root()
    env = os.environ.get("ANYCHIP_SAMPLE_RECORDS")
    if env:
        cand = Path(env)
        if cand.is_dir():
            return cand / f"{sku_id}.json"
        return cand
    return root / RECORDS_DIR / f"{sku_id}.json"


def _chip_unit_samples(sku_id, root):
    """Read Phase 9 samples across chips/<vendor>/<chip-id>/records/<unit-id>/."""
    try:
        from chip_layout.paths import find_chip
    except ImportError:
        return None
    try:
        _vendor, _chip, folder = find_chip(sku_id, root=root)
    except KeyError:
        return None
    records_dir = folder / "records"
    if not records_dir.is_dir():
        return None
    samples = []
    census = None
    sources = []
    for unit in sorted(p for p in records_dir.iterdir() if p.is_dir()):
        for name in ("samples.json", "unit-variation.json"):
            path = unit / name
            if not path.is_file():
                continue
            data = read_json(path)
            if data.get("fixture") or data.get("label") == FIXTURE_LABEL:
                continue
            sources.append(str(path.relative_to(root)))
            for sample in data.get("samples") or []:
                row = dict(sample)
                row.setdefault("unit_id", unit.name)
                samples.append(row)
            if data.get("census") and census is None:
                census = data.get("census")
    if not samples and census is None:
        return None
    return {
        "sku_id": sku_id,
        "samples": samples,
        "census": census,
        "source_record": sources[0] if sources else None,
        "unit_sources": sources,
        "n_units": len({s.get("unit_id") for s in samples if s.get("unit_id")}),
    }


def load_sample_set(sku_id, *, root=None, path=None):
    root = Path(root) if root else repo_root()
    path = Path(path) if path else records_path_for(sku_id, root=root)
    if path.is_file():
        data = read_json(path)
        assert_not_blocked(data, str(path))
        return data
    return _chip_unit_samples(sku_id, root)


def which(name):
    from shutil import which as _which
    return _which(name)


def run_cmd(argv, timeout=60, env=None):
    import subprocess
    refuse_write_argv(argv)
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, env=env)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except FileNotFoundError:
        return 127, "", f"{argv[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"{argv[0]}: timeout after {timeout}s"


def refuse_write_argv(argv):
    blob = " ".join(str(part) for part in (argv or [])).lower()
    for token in FORBIDDEN_WRITE_TOKENS:
        if token in blob:
            raise ValueError(
                "refusing non-read-only command: " + " ".join(str(p) for p in argv)
            )
    return argv


def parse_int(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text, 0) if text.lower().startswith("0x") else int(text)
    except ValueError:
        try:
            return int(float(text))
        except ValueError:
            return None


def parse_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def wall(reason, *, path=None, reader=None):
    rec = {
        "status": "wall",
        "reason": reason,
        "path": path,
        "reader": reader,
    }
    return assert_not_blocked(rec, "wall")
