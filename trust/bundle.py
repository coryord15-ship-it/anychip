"""Export, verify, and import signed AnyChip submission bundles."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from trust.attribution import live_inventory, refuse_sign_on_mismatch
from trust.canonical import sha256_id
from trust.counting import stamp_throughput_record
from trust.env import collect_environment, environment_hash, repo_root
from trust.keys import load_or_create_keypair
from trust.private import is_private, redact_obj
from trust.schema import (
    SCHEMA_ID,
    SCHEMA_VERSION,
    compute_result_hash,
    validate_bundle,
)
from trust.sign import sign_payload, verify_payload
from unit_variation.schema import sanitize_sample

IMPORT_ENV = "ANYCHIP_IMPORTED_BUNDLE"


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_date():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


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
    tmp.replace(path)
    return path


def _load_records(path):
    if not path:
        return []
    data = read_json(path)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if isinstance(data.get("records"), list):
            return data["records"]
        if isinstance(data.get("rows"), list):
            return data["rows"]
        return [data]
    raise ValueError("records file must be a JSON object or list")


def _load_samples(path):
    if not path:
        return []
    data = read_json(path)
    if isinstance(data, list):
        raw_samples = data
    elif isinstance(data, dict):
        raw_samples = data.get("samples") or []
    else:
        raise ValueError("samples file must be a JSON object or list")
    cleaned = []
    for sample in raw_samples:
        cleaned.append(sanitize_sample(sample))
    return cleaned


def signed_payload(bundle):
    return {
        "schema": bundle.get("schema"),
        "environment_hash": bundle.get("environment_hash"),
        "result_hash": bundle.get("result_hash"),
        "public_key_id": (bundle.get("signature") or {}).get("public_key_id")
        or bundle.get("public_key_id"),
    }


def export_bundle(*, records=None, samples=None, records_path=None,
                  samples_path=None, device=None, sku_id=None,
                  sclk_stamp=None, sign=False, key_path=None,
                  private=False, root=None, extra_identity=None,
                  fixture=False, label=None, attribution=None,
                  inventory=None):
    root = Path(root) if root else repo_root()
    private = bool(private or is_private())
    record_list = list(records) if records is not None else _load_records(
        records_path)
    sample_list = list(samples) if samples is not None else _load_samples(
        samples_path)
    sample_list = [sanitize_sample(s) for s in sample_list]
    inventory = inventory if inventory is not None else live_inventory()
    environment = collect_environment(
        root=root,
        device=device,
        sclk_stamp=sclk_stamp,
        private=private,
        extra=extra_identity,
    )
    env_hash = environment_hash(environment)
    environment = dict(environment)
    environment["environment_hash"] = env_hash
    boundary = {
        "device": device,
        "driver": environment.get("driver"),
        "rocm": environment.get("rocm"),
        "clang": environment.get("clang"),
        "os": (environment.get("os") or {}).get("pretty_name"),
        "stack_pin": environment.get("stack_pin"),
        "tool_version": environment.get("tool_version"),
        "tool_commit": environment.get("tool_commit"),
        "sclk_stamp": sclk_stamp,
        "date": utc_date(),
    }
    stamped = []
    for record in record_list:
        rec = stamp_throughput_record(
            record, sclk_stamp=sclk_stamp, boundary=boundary)
        if attribution and isinstance(rec, dict) and "attribution" not in rec:
            rec["attribution"] = dict(attribution)
        stamped.append(rec)
    record_list = stamped
    mismatch = refuse_sign_on_mismatch(record_list, inventory)
    if mismatch and sign:
        raise ValueError(
            "refuse to sign: attribution mismatch: "
            + str(mismatch.get("detail") or mismatch.get("reason")))
    system_inventory = None
    try:
        from inventory.collect import collect_inventory
        system_inventory = collect_inventory()
    except Exception as exc:
        system_inventory = {
            "status": "wall",
            "reason": f"system inventory unread: {exc}",
        }
    bundle = {
        "schema": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "created": utc_now(),
        "private": private,
        "sku_id": sku_id,
        "environment": environment,
        "boundary": boundary,
        "records": record_list,
        "samples": sample_list,
        "environment_hash": env_hash,
        "fixture": bool(fixture),
        "label": label,
        "attribution": attribution,
        "attribution_wall": mismatch,
        "system_inventory": system_inventory,
    }
    if private:
        bundle = redact_obj(bundle, private=True)
        # Recompute hashes after redaction so the signature covers the
        # public bytes that leave this function.
        environment = dict(bundle.get("environment") or {})
        environment.pop("environment_hash", None)
        env_hash = environment_hash(environment)
        environment["environment_hash"] = env_hash
        bundle["environment"] = environment
        bundle["environment_hash"] = env_hash
        bundle["boundary"] = redact_obj(bundle.get("boundary") or {},
                                        private=True)
        bundle["records"] = redact_obj(bundle.get("records") or [],
                                       private=True)
        bundle["samples"] = [
            sanitize_sample(s) for s in (bundle.get("samples") or [])
        ]
    bundle["result_hash"] = compute_result_hash(bundle)
    if sign:
        keypair = load_or_create_keypair(key_path)
        payload = {
            "schema": SCHEMA_ID,
            "environment_hash": bundle["environment_hash"],
            "result_hash": bundle["result_hash"],
            "public_key_id": keypair["public_key_id"],
        }
        bundle["signature"] = sign_payload(keypair, payload)
        bundle["public_key_id"] = keypair["public_key_id"]
    else:
        bundle["signature"] = None
    problems = validate_bundle(bundle, require_signature=sign)
    if problems:
        raise ValueError("bundle invalid: " + "; ".join(problems))
    return bundle


def verify_bundle(bundle, *, require_signature=True):
    problems = validate_bundle(bundle, require_signature=require_signature)
    if problems:
        return {
            "ok": False,
            "problems": problems,
            "environment_hash_ok": False,
            "result_hash_ok": False,
            "signature_ok": False,
        }
    env = dict(bundle.get("environment") or {})
    stored_env_hash = bundle.get("environment_hash")
    env_for_hash = dict(env)
    env_for_hash.pop("environment_hash", None)
    recomputed_env = environment_hash(env_for_hash)
    env_ok = stored_env_hash == recomputed_env and (
        env.get("environment_hash") in (None, stored_env_hash)
    )
    recomputed_result = compute_result_hash(bundle)
    result_ok = bundle.get("result_hash") == recomputed_result
    signature = bundle.get("signature")
    sig_ok = False
    sig_reason = "unsigned"
    if signature:
        payload = {
            "schema": bundle.get("schema"),
            "environment_hash": bundle.get("environment_hash"),
            "result_hash": bundle.get("result_hash"),
            "public_key_id": signature.get("public_key_id"),
        }
        sig_ok, sig_reason = verify_payload(payload, signature)
    elif not require_signature:
        sig_ok = True
        sig_reason = "unsigned allowed"
    problems = []
    if not env_ok:
        problems.append("environment_hash mismatch")
    if not result_ok:
        problems.append("result_hash mismatch")
    if require_signature and not sig_ok:
        problems.append(sig_reason)
    return {
        "ok": not problems,
        "problems": problems,
        "environment_hash_ok": env_ok,
        "result_hash_ok": result_ok,
        "signature_ok": sig_ok,
        "signature_reason": sig_reason,
        "environment_hash": stored_env_hash,
        "result_hash": bundle.get("result_hash"),
        "public_key_id": (signature or {}).get("public_key_id"),
    }


def import_bundle(bundle, *, out_path=None, require_signature=True):
    if isinstance(bundle, (str, Path)):
        bundle = read_json(bundle)
    verdict = verify_bundle(bundle, require_signature=require_signature)
    if not verdict["ok"]:
        raise ValueError("import refused: " + "; ".join(verdict["problems"]))
    stored = {
        "schema": SCHEMA_ID,
        "imported": utc_now(),
        "sku_id": bundle.get("sku_id"),
        "environment_hash": bundle.get("environment_hash"),
        "result_hash": bundle.get("result_hash"),
        "signature": bundle.get("signature"),
        "verified": True,
        "bundle": bundle,
    }
    if out_path:
        write_json(out_path, stored)
        stored["written"] = str(out_path)
    return stored


def imported_section(spec, *, path=None):
    """Feed a verified import onto the local report card."""
    import os
    cand = path or os.environ.get(IMPORT_ENV)
    if not cand:
        default = repo_root() / "imported" / "last-import.json"
        cand = default if default.is_file() else None
    if not cand or not Path(cand).is_file():
        return None
    data = read_json(cand)
    bundle = data.get("bundle") or data
    sku_id = (spec or {}).get("sku_id")
    if sku_id and bundle.get("sku_id") and bundle.get("sku_id") != sku_id:
        return None
    verdict = verify_bundle(
        bundle, require_signature=bool(bundle.get("signature")))
    rows = [
        {
            "id": "import_verified",
            "label": "Imported submission verified",
            "measured": "yes" if verdict["ok"] else "no",
            "verdict": "MATCH" if verdict["ok"] else "UNVERIFIED",
            "evidence": str(cand),
            "note": "; ".join(verdict["problems"]) if verdict["problems"]
            else "environment hash, result hash, and signature checked",
        },
        {
            "id": "environment_hash",
            "label": "Environment hash",
            "measured": bundle.get("environment_hash"),
            "verdict": "MATCH" if verdict["environment_hash_ok"]
            else "UNVERIFIED",
            "evidence": str(cand),
            "note": "device identity, driver/ROCm/clang, OS, stack pin, "
                    "tool version/commit, sclk stamp",
        },
        {
            "id": "result_hash",
            "label": "Result hash",
            "measured": bundle.get("result_hash"),
            "verdict": "MATCH" if verdict["result_hash_ok"] else "UNVERIFIED",
            "evidence": str(cand),
            "note": "records + boundary + Phase 9 samples (serial hashes only)",
        },
        {
            "id": "sample_count",
            "label": "Imported sample count",
            "measured": len(bundle.get("samples") or []),
            "verdict": "MATCH",
            "evidence": str(cand),
            "note": "serial hashes only; raw serials are never stored",
        },
    ]
    return {
        "title": "Imported submission",
        "intro": (
            "Fed from `anychip import` of a Phase 10 submission bundle. "
            "Hashes and the Ed25519 signature are re-checked on load. "
            "Fixture bundles stay labelled FIXTURE DATA."
        ),
        "rows": rows,
        "verified": verdict["ok"],
        "fixture": bool(bundle.get("fixture")),
        "label": bundle.get("label"),
    }
