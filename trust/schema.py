"""Validate AnyChip Phase 10 submission bundles."""
from __future__ import annotations

from trust.canonical import sha256_id
from trust.counting import validate_throughput_records
from unit_variation.common import RAW_SERIAL_KEYS, SERIAL_HASH_RE

SCHEMA_ID = "anychip.submission.v1"
SCHEMA_VERSION = 1
REQUIRED = (
    "schema",
    "schema_version",
    "environment",
    "boundary",
    "records",
    "samples",
    "environment_hash",
    "result_hash",
)
BOUNDARY_FIELDS = (
    "device",
    "driver",
    "rocm",
    "clang",
    "os",
    "stack_pin",
    "tool_version",
    "tool_commit",
    "sclk_stamp",
    "date",
)


def _walk_raw_serials(obj, path, problems):
    if isinstance(obj, dict):
        for key, value in obj.items():
            here = f"{path}.{key}" if path else key
            if key in RAW_SERIAL_KEYS:
                problems.append(f"raw serial field {here} is forbidden")
            _walk_raw_serials(value, here, problems)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _walk_raw_serials(item, f"{path}[{i}]", problems)


def result_payload(bundle):
    payload = {
        "boundary": bundle.get("boundary"),
        "records": bundle.get("records"),
        "samples": bundle.get("samples"),
        "sku_id": bundle.get("sku_id"),
    }
    if "system_inventory" in bundle:
        payload["system_inventory"] = bundle.get("system_inventory")
    return payload


def compute_result_hash(bundle):
    return sha256_id(result_payload(bundle))


def validate_bundle(bundle, *, require_signature=False):
    problems = []
    if not isinstance(bundle, dict):
        return ["bundle is not an object"]
    for key in REQUIRED:
        if key not in bundle:
            problems.append(f"missing {key}")
    if bundle.get("schema") not in (None, SCHEMA_ID) and "schema" in bundle:
        if bundle.get("schema") != SCHEMA_ID:
            problems.append(f"schema must be {SCHEMA_ID}")
    if "schema_version" in bundle and bundle.get("schema_version") != SCHEMA_VERSION:
        problems.append("schema_version must be 1")
    env = bundle.get("environment")
    if env is not None and not isinstance(env, dict):
        problems.append("environment must be an object")
    boundary = bundle.get("boundary")
    if boundary is not None:
        if not isinstance(boundary, dict):
            problems.append("boundary must be an object")
        else:
            for field in BOUNDARY_FIELDS:
                if field not in boundary:
                    problems.append(f"boundary.{field} missing")
    if "records" in bundle and not isinstance(bundle.get("records"), list):
        problems.append("records must be a list")
    samples = bundle.get("samples")
    if samples is not None:
        if not isinstance(samples, list):
            problems.append("samples must be a list")
        else:
            for i, sample in enumerate(samples):
                if not isinstance(sample, dict):
                    problems.append(f"samples[{i}] is not an object")
                    continue
                serial_hash = sample.get("serial_hash")
                if serial_hash is not None and not SERIAL_HASH_RE.match(
                        str(serial_hash)):
                    problems.append(
                        f"samples[{i}].serial_hash must be sha256:<64 hex>")
    _walk_raw_serials(bundle, "", problems)
    if isinstance(bundle.get("records"), list):
        problems.extend(validate_throughput_records(bundle.get("records")))
        for i, record in enumerate(bundle.get("records") or []):
            if isinstance(record, dict) and record.get("attribution_wall"):
                reason = (record.get("attribution_wall") or {}).get("reason")
                if reason == "attribution mismatch":
                    problems.append(
                        f"records[{i}]: attribution mismatch; refuse to sign")
    env = bundle.get("environment") or {}
    if isinstance(env, dict) and env.get("attribution_wall"):
        reason = (env.get("attribution_wall") or {}).get("reason")
        if reason == "attribution mismatch":
            problems.append("environment attribution mismatch; refuse to sign")
    signature = bundle.get("signature")
    if require_signature and not signature:
        problems.append("signature required")
    if signature is not None:
        if not isinstance(signature, dict):
            problems.append("signature must be an object")
        else:
            for field in ("alg", "public_key", "public_key_id", "value"):
                if not signature.get(field):
                    problems.append(f"signature.{field} missing")
    blob = str(bundle)
    if "BLOCKED" in blob:
        problems.append("BLOCKED is not a submission status")
    return problems
