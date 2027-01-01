#!/usr/bin/env python3
"""Verify an AnyChip submission bundle: schema hashes + Ed25519 signature.

Submissions are data only. This script never executes submitter code.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from canonical import canonical_bytes, sha256_id
from counting import validate_throughput_records

SCHEMA_ID = "anychip.submission.v1"
RAW_SERIAL_KEYS = (
    "serial", "serial_number", "serialNumber", "SerialNumber",
    "unique_id", "uniqueId", "asic_serial", "board_serial",
)
HASH_RE_PREFIX = "sha256:"


def environment_hash(environment):
    payload = dict(environment or {})
    payload.pop("environment_hash", None)
    return sha256_id(payload)


def result_hash(bundle):
    return sha256_id({
        "boundary": bundle.get("boundary"),
        "records": bundle.get("records"),
        "samples": bundle.get("samples"),
        "sku_id": bundle.get("sku_id"),
    })


def _walk_serials(obj, problems, path=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            here = f"{path}.{key}" if path else key
            if key in RAW_SERIAL_KEYS:
                problems.append(f"raw serial field {here} is forbidden")
            _walk_serials(value, problems, here)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _walk_serials(item, problems, f"{path}[{i}]")


def validate_schema(bundle):
    problems = []
    if not isinstance(bundle, dict):
        return ["bundle is not an object"]
    if bundle.get("schema") != SCHEMA_ID:
        problems.append(f"schema must be {SCHEMA_ID}")
    if bundle.get("schema_version") != 1:
        problems.append("schema_version must be 1")
    for key in ("environment", "boundary", "records", "samples",
                "environment_hash", "result_hash"):
        if key not in bundle:
            problems.append(f"missing {key}")
    if not isinstance(bundle.get("records"), list):
        problems.append("records must be a list")
    if not isinstance(bundle.get("samples"), list):
        problems.append("samples must be a list")
    else:
        for i, sample in enumerate(bundle["samples"]):
            if not isinstance(sample, dict):
                problems.append(f"samples[{i}] is not an object")
                continue
            serial_hash = sample.get("serial_hash")
            if serial_hash is not None:
                text = str(serial_hash)
                if not (text.startswith(HASH_RE_PREFIX) and len(text) == 71):
                    problems.append(
                        f"samples[{i}].serial_hash must be sha256:<64 hex>")
    _walk_serials(bundle, problems)
    if isinstance(bundle.get("records"), list):
        problems.extend(validate_throughput_records(bundle.get("records")))
        for i, record in enumerate(bundle.get("records") or []):
            wall = record.get("attribution_wall") if isinstance(record, dict) else None
            if isinstance(wall, dict) and wall.get("reason") == "attribution mismatch":
                problems.append(
                    f"records[{i}]: attribution mismatch; refuse to accept")
    boundary = bundle.get("boundary")
    if isinstance(boundary, dict):
        for field in ("device", "driver", "rocm", "clang", "os", "stack_pin",
                      "tool_version", "tool_commit", "sclk_stamp", "date"):
            if field not in boundary:
                problems.append(f"boundary.{field} missing")
    if "BLOCKED" in json.dumps(bundle):
        problems.append("BLOCKED is not a submission status")
    return problems


def verify_signature(bundle):
    signature = bundle.get("signature")
    if not isinstance(signature, dict):
        return False, "signature missing"
    if signature.get("alg") != "ed25519":
        return False, "signature alg must be ed25519"
    try:
        public_raw = base64.b64decode(signature["public_key"].encode("ascii"))
        expected_id = sha256_id(public_raw)
        if signature.get("public_key_id") != expected_id:
            return False, "public_key_id does not match public_key"
        payload = {
            "schema": bundle.get("schema"),
            "environment_hash": bundle.get("environment_hash"),
            "result_hash": bundle.get("result_hash"),
            "public_key_id": signature.get("public_key_id"),
        }
        public = Ed25519PublicKey.from_public_bytes(public_raw)
        public.verify(
            base64.b64decode(signature["value"].encode("ascii")),
            canonical_bytes(payload),
        )
    except (InvalidSignature, KeyError, ValueError, TypeError) as exc:
        return False, f"signature verification failed: {exc}"
    return True, "ok"


def verify_bundle(bundle, *, require_signature=True):
    problems = validate_schema(bundle)
    env = dict(bundle.get("environment") or {})
    env_ok = bundle.get("environment_hash") == environment_hash(env)
    result_ok = bundle.get("result_hash") == result_hash(bundle)
    if not env_ok:
        problems.append("environment_hash mismatch")
    if not result_ok:
        problems.append("result_hash mismatch")
    sig_ok = False
    if require_signature:
        sig_ok, reason = verify_signature(bundle)
        if not sig_ok:
            problems.append(reason)
    else:
        sig_ok = True
    return {
        "ok": not problems,
        "problems": problems,
        "environment_hash_ok": env_ok,
        "result_hash_ok": result_ok,
        "signature_ok": sig_ok,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Verify one submission bundle")
    ap.add_argument("bundle")
    ap.add_argument("--allow-unsigned", action="store_true")
    args = ap.parse_args(argv)
    bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
    verdict = verify_bundle(
        bundle, require_signature=not args.allow_unsigned)
    if verdict["ok"]:
        print("ok")
        return 0
    print("verify failed: " + "; ".join(verdict["problems"]), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
