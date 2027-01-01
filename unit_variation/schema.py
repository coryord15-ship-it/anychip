"""Validate and sanitize Phase 9 sample records.

Raw serials are hashed and dropped. Community samples need a Phase 10
Ed25519 signature before they enter the signed census.
"""
from __future__ import annotations

from unit_variation.common import (
    RAW_SERIAL_KEYS,
    SERIAL_HASH_RE,
    assert_not_blocked,
    hash_serial,
    looks_like_raw_serial_key,
)

REQUIRED = (
    "schema",
    "sample_id",
    "serial_hash",
    "sku_id",
    "board_vendor",
    "bios_version",
    "stack_pin",
    "origin",
)
ORIGINS = ("owner", "community")
SIGNING_STATUSES = (
    "not_applicable",
    "phase10_pending",
    "signed",
    "rejected",
)


def community_defaults(origin):
    if origin == "community":
        return {
            "submitted": True,
            "signature": None,
            "signature_alg": None,
            "public_key_id": None,
            "signing_status": "phase10_pending",
        }
    return {
        "submitted": False,
        "signature": None,
        "signature_alg": None,
        "public_key_id": None,
        "signing_status": "not_applicable",
    }


def _drop_raw_serials(obj, found):
    if isinstance(obj, dict):
        cleaned = {}
        for key, value in obj.items():
            if looks_like_raw_serial_key(key):
                found.append((key, value))
                continue
            cleaned[key] = _drop_raw_serials(value, found)
        return cleaned
    if isinstance(obj, list):
        return [_drop_raw_serials(item, found) for item in obj]
    return obj


def sanitize_sample(raw):
    """Return a schema-shaped sample. Raw serials are hashed, never stored."""
    if not isinstance(raw, dict):
        raise ValueError("sample must be an object")
    found = []
    data = _drop_raw_serials(dict(raw), found)
    serial_hash = data.get("serial_hash")
    if serial_hash:
        hashed = hash_serial(serial_hash)
        data["serial_hash"] = hashed
    elif found:
        # Hash the first raw serial a reader supplied, then drop it.
        data["serial_hash"] = hash_serial(found[0][1])
    if data.get("vbios_version") and not data.get("bios_version"):
        data["bios_version"] = data.get("vbios_version")
    origin = data.get("origin") or "owner"
    data["origin"] = origin
    community = dict(community_defaults(origin))
    community.update(data.get("community") or {})
    if origin == "community" and not community.get("signature"):
        community["signing_status"] = "phase10_pending"
        community["submitted"] = True
    data["community"] = community
    data.setdefault("schema", 1)
    data.setdefault("measurements", {})
    problems = validate_sample(data, allow_missing_hash=True)
    if problems:
        raise ValueError("sample invalid: " + "; ".join(problems))
    return assert_not_blocked(data, data.get("sample_id") or "sample")


def validate_sample(sample, *, allow_missing_hash=False):
    problems = []
    if not isinstance(sample, dict):
        return ["sample is not an object"]
    for key in REQUIRED:
        if key not in sample:
            problems.append(f"missing {key}")
    if sample.get("schema") not in (1, None) and "schema" in sample:
        if sample.get("schema") != 1:
            problems.append("schema must be 1")
    origin = sample.get("origin")
    if origin is not None and origin not in ORIGINS:
        problems.append("origin must be owner or community")
    serial_hash = sample.get("serial_hash")
    if serial_hash is None:
        if not allow_missing_hash:
            problems.append("serial_hash missing")
    elif not SERIAL_HASH_RE.match(str(serial_hash)):
        problems.append("serial_hash must be sha256:<64 hex digits>")
    for key in RAW_SERIAL_KEYS:
        if key in sample:
            problems.append(f"raw serial field {key} is forbidden")
    stack = sample.get("stack_pin")
    if stack is not None and not isinstance(stack, dict):
        problems.append("stack_pin must be an object")
    elif isinstance(stack, dict):
        if "rocm" not in stack:
            problems.append("stack_pin.rocm missing")
        if "driver" not in stack:
            problems.append("stack_pin.driver missing")
    community = sample.get("community")
    if community is not None:
        if not isinstance(community, dict):
            problems.append("community must be an object")
        else:
            status = community.get("signing_status")
            if status is not None and status not in SIGNING_STATUSES:
                problems.append("unknown community.signing_status")
            if origin == "community" and community.get("signature") is None:
                if status not in (None, "phase10_pending"):
                    problems.append(
                        "unsigned community sample must stay phase10_pending")
    blob = str(sample)
    if "BLOCKED" in blob:
        problems.append("BLOCKED is not a sample status")
    return problems


def validate_sample_set(bundle):
    problems = []
    if not isinstance(bundle, dict):
        return ["sample set is not an object"]
    samples = bundle.get("samples")
    if not isinstance(samples, list):
        return ["samples must be a list"]
    sku = bundle.get("sku_id")
    for i, sample in enumerate(samples):
        for item in validate_sample(sample):
            problems.append(f"samples[{i}]: {item}")
        if sku and sample.get("sku_id") and sample.get("sku_id") != sku:
            problems.append(
                f"samples[{i}]: sku_id {sample.get('sku_id')} != set {sku}")
    return problems
