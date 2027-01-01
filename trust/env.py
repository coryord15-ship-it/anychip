"""Collect the per-run environment stamp used in the environment hash."""
from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path

from trust.canonical import sha256_id
from trust.private import is_private, redact_obj

TOOL_VERSION = "0.1.0"


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent.parent
    if (here / "specs" / "index.json").is_file():
        return here
    return Path.cwd()


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _git_commit(root):
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    text = (proc.stdout or "").strip()
    return text or None


def _os_release():
    path = Path("/etc/os-release")
    data = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            data[key] = value.strip().strip('"')
    except OSError:
        pass
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "pretty_name": data.get("PRETTY_NAME") or platform.platform(),
    }


def stack_pin_from_lock(root=None):
    root = Path(root) if root else repo_root()
    lock_path = root / "upstream.lock.json"
    lock = _read_json(lock_path) or {}
    host = lock.get("host") or {}
    rocm = lock.get("rocm") or {}
    clang = None
    trees = lock.get("source_trees") or {}
    staging = trees.get("staging-llvm") or {}
    if staging.get("clang"):
        clang = str(staging.get("clang"))
    pin = {
        "lock_file": "upstream.lock.json",
        "lock_sha256": sha256_id(lock) if lock else None,
        "rocm": rocm.get("version"),
        "driver": rocm.get("driver"),
        "clang": clang,
        "os": host.get("os"),
        "kernel": host.get("kernel"),
        "cpu": host.get("cpu"),
    }
    return pin, lock


def collect_environment(*, root=None, device=None, sclk_stamp=None,
                        private=False, extra=None):
    root = Path(root) if root else repo_root()
    pin, _lock = stack_pin_from_lock(root)
    env = {
        "device_identity": {
            "device": device,
        },
        "driver": pin.get("driver"),
        "rocm": pin.get("rocm"),
        "clang": pin.get("clang"),
        "os": _os_release(),
        "stack_pin": pin,
        "tool_version": TOOL_VERSION,
        "tool_commit": _git_commit(root),
        "sclk_stamp": sclk_stamp,
    }
    if extra:
        env["device_identity"].update(extra)
    if private or is_private():
        env = redact_obj(env, private=True)
        env["private"] = True
    else:
        env["private"] = False
    return env


def environment_hash(environment):
    payload = dict(environment or {})
    payload.pop("environment_hash", None)
    return sha256_id(payload)
