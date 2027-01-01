"""Collect the per-run environment identity and hash it.

The environment hash covers device identity, driver / ROCm / clang, OS,
the stack pin from ``upstream.lock.json``, and the AnyChip tool version
plus git commit. Hostnames, usernames, and raw serials are never part
of the public environment payload.
"""
from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

from trust.canonical import sha256_file, sha256_hex
from trust.private import is_private, redact_record
from unit_variation.common import repo_root, sku_id_for_device

TOOL_NAME = "anychip"
TOOL_VERSION = "0.1.0"


def _git_commit(root):
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            return (proc.stdout or "").strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None


def _load_lock(root):
    path = Path(root) / "upstream.lock.json"
    if not path.is_file():
        return None, None
    import json
    with open(path, encoding="utf-8") as fh:
        lock = json.load(fh)
    return lock, sha256_file(path)


def collect_environment(*, root=None, device=None, identity=None, stack=None):
    """Build the environment object that is hashed and signed."""
    root = Path(root) if root else repo_root()
    lock, lock_hash = _load_lock(root)
    lock = lock or {}
    host = lock.get("host") or {}
    rocm = lock.get("rocm") or {}
    clang = ((lock.get("source_trees") or {}).get("staging-llvm") or {}).get("clang")
    ident = dict(identity or {})
    if device and not ident.get("sku_id"):
        ident["sku_id"] = sku_id_for_device(device)
    if device and not ident.get("device"):
        ident["device"] = device
    env = {
        "device_identity": {
            "device": ident.get("device") or device,
            "sku_id": ident.get("sku_id"),
            "name": ident.get("name"),
            "arch": ident.get("arch"),
            "vendor": ident.get("vendor"),
            "kind": ident.get("kind"),
            "serial_hash": ident.get("serial_hash"),
        },
        "driver": (stack or {}).get("driver") or rocm.get("driver"),
        "rocm": (stack or {}).get("rocm") or rocm.get("version"),
        "clang": (stack or {}).get("clang") or clang,
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "lock_os": host.get("os"),
            "lock_kernel": host.get("kernel"),
        },
        "stack_pin": {
            "lock_file": "upstream.lock.json",
            "lock_sha256": lock_hash,
            "schema_version": lock.get("schema_version"),
            "rocm": rocm.get("version"),
            "driver": rocm.get("driver"),
            "generated": lock.get("generated"),
        },
        "tool": {
            "name": TOOL_NAME,
            "version": TOOL_VERSION,
            "commit": _git_commit(root),
        },
    }
    env = redact_record(env, force=True)
    return env


def environment_hash(environment):
    return sha256_hex(environment)
