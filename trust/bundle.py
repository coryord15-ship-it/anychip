"""Versioned submission bundle: build, validate, export helpers, import."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from trust.canonical import sha256_hex
from trust.environment import collect_environment, environment_hash
from trust.private import is_private, redact_record
from unit_variation.common import (
    RAW_SERIAL_KEYS,
    SERIAL_HASH_RE,
    assert_not_blocked,
    hash_serial,
    repo_root,
    sku_id_for_device,
)
from unit_variation.schema import sanitize_sample, validate_sample

SCHEMA_ID = "anychip.submission.v1"
SCHEMA_VERSION = 1
CELL_STATUSES = ("NATIVE", "EMULATED", "WALL")
HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
IMPORTED_DIR = "trust/imported"
EXECUTABLE_SUFFIXES = (
    ".py", ".pyc", ".pyo", ".sh", ".bash", ".exe", ".so", ".dll",
    ".dylib", ".bat", ".cmd", ".ps1", ".rb", ".pl", ".js",
)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def result_hash_for(records, samples):
    """Hash the measurement payload. Boundary fields ride on each record."""
    payload = {
        "records": records or [],
        "samples": samples or [],
    }
    return sha256_hex(payload)


def _drop_raw_serials_from_sample(sample):
    sample = dict(sample or {})
    raw = None
    for key in list(sample):
        if key in RAW_SERIAL_KEYS:
            raw = sample.pop(key)
    if raw is not None and not sample.get("serial_hash"):
        sample["serial_hash"] = hash_serial(raw)
    if sample.get("serial_hash"):
        sample["serial_hash"] = hash_serial(sample["serial_hash"])
    return sample


def normalize_record(raw):
    rec = dict(raw or {})
    status = str(rec.get("status") or "").upper()
    if status not in CELL_STATUSES:
        raise ValueError(
            f"record status must be NATIVE, EMULATED, or WALL; got {rec.get('status')!r}")
    rec["status"] = status
    rec.setdefault("boundary", {})
    rec.setdefault("measured", None)
    rec.setdefault("unit", None)
    rec.setdefault("kind", None)
    rec.setdefault("evidence", None)
    if status == "NATIVE" and rec.get("measured") is None:
        raise ValueError(f"NATIVE record {rec.get('id')} needs a measured number")
    if status == "EMULATED" and not rec.get("emulation"):
        rec["emulation"] = {
            "fixpack": rec.get("fixpack") or "DRAFT - NOT POSTED",
            "note": "emulation path; link the fix pack or emulation code",
        }
    if status == "WALL" and not rec.get("wall_reason"):
        rec["wall_reason"] = rec.get("note") or "wall recorded"
    blob = json.dumps(rec)
    if "BLOCKED" in blob:
        raise ValueError("BLOCKED is not a record status")
    return rec


def normalize_sample(raw):
    sample = _drop_raw_serials_from_sample(raw)
    if sample.get("schema") is None:
        sample["schema"] = 1
    if sample.get("origin") is None:
        sample["origin"] = "owner"
    if sample.get("stack_pin") is None:
        sample["stack_pin"] = {"rocm": None, "driver": None}
    if sample.get("board_vendor") is None and "board_vendor" not in sample:
        sample["board_vendor"] = None
    if sample.get("bios_version") is None and "bios_version" not in sample:
        sample["bios_version"] = sample.get("vbios_version")
    try:
        sample = sanitize_sample(sample)
    except ValueError:
        # Keep a minimal public sample if Phase 9 optional fields are absent.
        if not sample.get("sample_id") or not sample.get("sku_id"):
            raise
        if sample.get("serial_hash") and not SERIAL_HASH_RE.match(
                str(sample["serial_hash"])):
            raise
    return sample


def validate_bundle(bundle, *, require_signature=False):
    problems = []
    if not isinstance(bundle, dict):
        return ["bundle is not an object"]
    if bundle.get("schema") != SCHEMA_ID:
        problems.append(f"schema must be {SCHEMA_ID}")
    if bundle.get("schema_version") != SCHEMA_VERSION:
        problems.append("schema_version must be 1")
    for key in ("bundle_id", "created", "environment", "environment_hash",
                "records", "samples", "result_hash"):
        if key not in bundle:
            problems.append(f"missing {key}")
    env_hash = bundle.get("environment_hash")
    if env_hash and not HASH_RE.match(str(env_hash)):
        problems.append("environment_hash must be sha256:<64 hex>")
    res_hash = bundle.get("result_hash")
    if res_hash and not HASH_RE.match(str(res_hash)):
        problems.append("result_hash must be sha256:<64 hex>")
    records = bundle.get("records")
    if records is not None and not isinstance(records, list):
        problems.append("records must be a list")
    else:
        for i, rec in enumerate(records or []):
            if not isinstance(rec, dict):
                problems.append(f"records[{i}] is not an object")
                continue
            status = rec.get("status")
            if status not in CELL_STATUSES:
                problems.append(
                    f"records[{i}].status must be NATIVE, EMULATED, or WALL")
            if status == "NATIVE" and rec.get("measured") is None:
                problems.append(f"records[{i}] NATIVE needs measured")
            for key in RAW_SERIAL_KEYS:
                if key in rec:
                    problems.append(f"records[{i}] raw serial field {key}")
    samples = bundle.get("samples")
    if samples is not None and not isinstance(samples, list):
        problems.append("samples must be a list")
    else:
        for i, sample in enumerate(samples or []):
            if not isinstance(sample, dict):
                problems.append(f"samples[{i}] is not an object")
                continue
            for key in RAW_SERIAL_KEYS:
                if key in sample:
                    problems.append(f"samples[{i}] raw serial field {key}")
            serial_hash = sample.get("serial_hash")
            if serial_hash is not None and not SERIAL_HASH_RE.match(str(serial_hash)):
                problems.append(
                    f"samples[{i}].serial_hash must be sha256:<64 hex>")
            for item in validate_sample(sample, allow_missing_hash=True):
                # Phase 9 required fields may be filled on export; still
                # reject raw serials and BLOCKED.
                if "raw serial" in item or "BLOCKED" in item:
                    problems.append(f"samples[{i}]: {item}")
    if require_signature:
        sig = bundle.get("signature") or {}
        if not sig.get("value") or sig.get("alg") != "ed25519":
            problems.append("signed bundle requires an ed25519 signature")
    blob = json.dumps(bundle)
    if "BLOCKED" in blob:
        problems.append("BLOCKED is not a bundle status")
    return problems


def build_bundle(*, records, samples=None, environment=None, root=None,
                 device=None, identity=None, private=None, fixture=False,
                 label=None, bundle_id=None):
    root = Path(root) if root else repo_root()
    private = is_private() if private is None else bool(private)
    records = [normalize_record(r) for r in (records or [])]
    samples = [normalize_sample(s) for s in (samples or [])]
    if environment is None:
        environment = collect_environment(
            root=root, device=device, identity=identity)
    records = redact_record(records, force=True)
    samples = redact_record(samples, force=True)
    environment = redact_record(environment, force=True)
    env_hash = environment_hash(environment)
    res_hash = result_hash_for(records, samples)
    created = utc_now()
    sku = None
    if records:
        sku = records[0].get("sku_id")
    elif samples:
        sku = samples[0].get("sku_id")
    elif device:
        sku = sku_id_for_device(device)
    bid = bundle_id or f"{sku or 'run'}-{created.replace(':', '').replace('-', '')}"
    bundle = {
        "schema": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "bundle_id": bid,
        "created": created,
        "submitter": {"public_key": None, "public_key_id": None},
        "environment": environment,
        "environment_hash": env_hash,
        "records": records,
        "samples": samples,
        "result_hash": res_hash,
        "signature": None,
        "private": private,
        "fixture": bool(fixture),
        "label": label,
        "sku_id": sku,
    }
    problems = validate_bundle(bundle)
    if problems:
        raise ValueError("bundle invalid: " + "; ".join(problems))
    return assert_not_blocked(bundle, "bundle")


def imported_dir(root=None):
    env = os.environ.get("ANYCHIP_IMPORTED")
    if env:
        return Path(env)
    root = Path(root) if root else repo_root()
    return root / IMPORTED_DIR


def import_bundle(bundle, *, root=None, dest=None, require_valid_signature=True):
    """Verify (when signed) and write the bundle into the local import store."""
    from trust.sign import verify_bundle

    problems = validate_bundle(
        bundle, require_signature=require_valid_signature)
    if problems:
        raise ValueError("import refused: " + "; ".join(problems))
    verification = None
    if bundle.get("signature"):
        verification = verify_bundle(bundle)
        if require_valid_signature and not verification.get("ok"):
            raise ValueError(
                "import refused: " + "; ".join(verification.get("problems") or []))
    dest_dir = Path(dest) if dest else imported_dir(root)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{bundle['bundle_id']}.json"
    stored = dict(bundle)
    stored["imported"] = True
    stored["verification"] = verification
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(stored, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return {"path": str(path), "bundle": stored, "verification": verification}


def load_imported(sku_id=None, *, root=None, dest=None):
    dest_dir = Path(dest) if dest else imported_dir(root)
    if not dest_dir.is_dir():
        return []
    out = []
    for path in sorted(dest_dir.glob("*.json")):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if sku_id and data.get("sku_id") and data.get("sku_id") != sku_id:
            # Also accept records that name the sku.
            rec_skus = {r.get("sku_id") for r in (data.get("records") or [])}
            if sku_id not in rec_skus:
                continue
        out.append(data)
    return out


def records_from_profile(root, device):
    """Copy measured profile cells into NATIVE / EMULATED / WALL records.

    Numbers are read from the committed profiles; they are never edited.
    """
    root = Path(root)
    sku_id = sku_id_for_device(device)
    profile_name = {
        "rx-9070-xt": "gfx1201.json",
        "rx-5700-xt": "gfx1010.json",
        "ryzen-9-9900x3d": "cpu.json",
    }.get(sku_id)
    if not profile_name:
        return []
    path = root / "profiles" / profile_name
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as fh:
        profile = json.load(fh)
    records = []
    status_map = {
        "native": "NATIVE",
        "shimmed": "EMULATED",
        "emulated": "EMULATED",
        "absent": "WALL",
    }
    for feature, cell in (profile.get("cells") or {}).items():
        raw_status = (cell or {}).get("status") or "unknown"
        mapped = status_map.get(raw_status)
        if mapped is None:
            continue
        rec = {
            "id": f"{sku_id}:{feature}",
            "sku_id": sku_id,
            "feature": feature,
            "status": mapped,
            "measured": cell.get("measured") if mapped != "WALL" else None,
            "unit": cell.get("unit"),
            "kind": cell.get("kind") or "profile",
            "boundary": cell.get("boundary") or {},
            "evidence": f"profiles/{profile_name}",
            "profile_status": raw_status,
        }
        if mapped == "EMULATED":
            rec["emulation"] = {
                "fixpack": "see fixpacks/ and upstream-drafts/fixpacks/",
                "profile_status": raw_status,
            }
            if rec["measured"] is None:
                # Emulated cells still carry the measured emulation number
                # when the profile recorded one.
                rec["measured"] = cell.get("measured")
        if mapped == "WALL":
            rec["wall_reason"] = cell.get("evidence") or "absent after a documented attempt"
            rec["measured"] = None
        if mapped == "NATIVE" and rec["measured"] is None:
            continue
        records.append(rec)
    return records


def load_records_file(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        return data, [], data
    records = data.get("records") or []
    samples = data.get("samples") or []
    return records, samples, data


def is_data_only_path(path):
    suffix = Path(path).suffix.lower()
    return suffix not in EXECUTABLE_SUFFIXES
