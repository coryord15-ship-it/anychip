#!/usr/bin/env python3
"""Validate one AnyChip submission bundle. DATA ONLY.

Checks: JSON schema shape, Ed25519 signature, raw-serial rejection,
executable-suffix rejection. Outliers are flagged by flag_outliers.py
and are not auto-rejected here.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

from canonical import canonical_bytes, sha256_hex

SCHEMA_ID = "anychip.submission.v1"
HASH_PREFIX = "sha256:"
RAW_SERIAL_KEYS = (
    "serial", "serial_number", "serialNumber", "SerialNumber",
    "unique_id", "uniqueId", "asic_serial", "board_serial",
)
CELL_STATUSES = ("NATIVE", "EMULATED", "WALL")
EXECUTABLE_SUFFIXES = {
    ".py", ".pyc", ".pyo", ".sh", ".bash", ".exe", ".so", ".dll",
    ".dylib", ".bat", ".cmd", ".ps1", ".rb", ".pl", ".js", ".mjs",
}


def _walk_raw_serials(obj, path="$"):
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in RAW_SERIAL_KEYS:
                found.append(f"{path}.{key}")
            found.extend(_walk_raw_serials(value, f"{path}.{key}"))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            found.extend(_walk_raw_serials(item, f"{path}[{i}]"))
    return found


def validate_shape(bundle):
    problems = []
    if not isinstance(bundle, dict):
        return ["bundle is not an object"]
    if bundle.get("schema") != SCHEMA_ID:
        problems.append(f"schema must be {SCHEMA_ID}")
    if bundle.get("schema_version") != 1:
        problems.append("schema_version must be 1")
    for key in ("bundle_id", "created", "environment", "environment_hash",
                "records", "samples", "result_hash", "signature"):
        if key not in bundle:
            problems.append(f"missing {key}")
    for key in ("environment_hash", "result_hash"):
        value = bundle.get(key) or ""
        if not (isinstance(value, str) and value.startswith(HASH_PREFIX)
                and len(value) == 71):
            problems.append(f"{key} must be sha256:<64 hex>")
    if not isinstance(bundle.get("records"), list):
        problems.append("records must be a list")
    else:
        for i, rec in enumerate(bundle["records"]):
            if not isinstance(rec, dict):
                problems.append(f"records[{i}] is not an object")
                continue
            if rec.get("status") not in CELL_STATUSES:
                problems.append(
                    f"records[{i}].status must be NATIVE, EMULATED, or WALL")
            if rec.get("status") == "NATIVE" and rec.get("measured") is None:
                problems.append(f"records[{i}] NATIVE needs measured")
    if not isinstance(bundle.get("samples"), list):
        problems.append("samples must be a list")
    sig = bundle.get("signature") or {}
    if not isinstance(sig, dict) or sig.get("alg") != "ed25519":
        problems.append("signature.alg must be ed25519")
    serials = _walk_raw_serials(bundle)
    for item in serials:
        problems.append(f"raw serial field {item}")
    blob = json.dumps(bundle)
    if "BLOCKED" in blob:
        problems.append("BLOCKED is not a submission status")
    return problems


def verify_hashes_and_signature(bundle):
    problems = []
    env = bundle.get("environment")
    records = bundle.get("records") or []
    samples = bundle.get("samples") or []
    computed_env = sha256_hex(env) if env is not None else None
    computed_result = sha256_hex({"records": records, "samples": samples})
    if bundle.get("environment_hash") != computed_env:
        problems.append("environment_hash mismatch")
    if bundle.get("result_hash") != computed_result:
        problems.append("result_hash mismatch")
    sig = bundle.get("signature") or {}
    public_hex = sig.get("public_key")
    value = sig.get("value")
    if not public_hex or not value:
        problems.append("signature missing")
        return problems
    payload = {
        "schema": bundle.get("schema"),
        "environment_hash": bundle.get("environment_hash"),
        "result_hash": bundle.get("result_hash"),
    }
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PublicKey,
        )
        public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_hex))
        public.verify(base64.b64decode(value), canonical_bytes(payload))
    except Exception as exc:  # noqa: BLE001 - verification failure is a problem
        problems.append(f"signature verification failed: {exc}")
    return problems


def check_path(path):
    path = Path(path)
    problems = []
    if path.suffix.lower() in EXECUTABLE_SUFFIXES:
        problems.append(f"executable file rejected: {path.name}")
        return problems
    if path.suffix.lower() != ".json":
        problems.append(f"submissions must be .json data files: {path.name}")
        return problems
    try:
        with open(path, encoding="utf-8") as fh:
            bundle = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"invalid JSON: {exc}"]
    problems.extend(validate_shape(bundle))
    problems.extend(verify_hashes_and_signature(bundle))
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validate AnyChip submissions")
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args(argv)
    failed = 0
    for raw in args.paths:
        path = Path(raw)
        problems = check_path(path)
        if problems:
            failed += 1
            print(f"FAIL {path}")
            for item in problems:
                print(f"  {item}")
        else:
            print(f"OK {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
