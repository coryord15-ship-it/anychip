"""Parse submission bundles as DATA and derive chips/ record paths.

Never execute, import, or check out contributor code. JSON only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from chip_layout.identity import chip_id_for, unit_id_for, vendor_for
from chip_layout.paths import sanitize_chip_id, sanitize_unit_id, sanitize_vendor
from trust.bundle import verify_bundle
from trust.schema import validate_bundle

MAX_BUNDLE_BYTES = 1_000_000
MAX_RECORDS = 500
TRAVERSAL = re.compile(r"(^|/|\\)\.\.(/|\\|$)")
SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9._+-]+$")


class BundleError(ValueError):
    pass


def parse_bundle_bytes(raw, *, max_bytes=MAX_BUNDLE_BYTES):
    if raw is None:
        raise BundleError("empty bundle")
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if len(raw) > max_bytes:
        raise BundleError(
            f"bundle too large ({len(raw)} bytes; max {max_bytes})")
    text = raw.decode("utf-8")
    stripped = text.strip()
    if not stripped:
        raise BundleError("empty bundle")
    if stripped[0] not in "{[":
        raise BundleError("bundle must be JSON; refusing non-JSON input")
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise BundleError(f"bundle is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BundleError("bundle must be a JSON object")
    return data


def parse_bundle_path(path, *, max_bytes=MAX_BUNDLE_BYTES):
    path = Path(path)
    size = path.stat().st_size
    if size > max_bytes:
        raise BundleError(f"bundle too large ({size} bytes; max {max_bytes})")
    return parse_bundle_bytes(path.read_bytes(), max_bytes=max_bytes)


def _reject_traversal(value, label):
    text = str(value or "")
    if TRAVERSAL.search(text) or text.startswith("/") or "\\" in text:
        raise BundleError(f"path traversal rejected in {label}: {value!r}")
    if ".." in text:
        raise BundleError(f"path traversal rejected in {label}: {value!r}")


def derive_record_path(bundle):
    """Derive chips/<vendor>/<chip-id>/records/<unit-id>/ from identity.

    Contributor-supplied paths are ignored. Traversal is rejected.
    """
    if not isinstance(bundle, dict):
        raise BundleError("bundle must be an object")
    identity = (
        bundle.get("inventory_identity")
        or bundle.get("identity")
        or (bundle.get("environment") or {}).get("device")
        or {}
    )
    if not isinstance(identity, dict):
        identity = {"arch": identity}
    # Never trust a contributor path field.
    for key in ("path", "record_path", "dest", "destination", "chip_path"):
        if bundle.get(key):
            _reject_traversal(bundle.get(key), key)
    try:
        vendor = vendor_for(identity) if identity else sanitize_vendor(
            bundle.get("vendor") or "unknown")
        if bundle.get("vendor") and not identity.get("vendor"):
            vendor = sanitize_vendor(bundle.get("vendor"))
        chip_id, _src, _raw = chip_id_for(identity) if identity else (
            sanitize_chip_id(bundle.get("chip_id") or "unknown"), "unknown", None)
        if bundle.get("chip_id") and chip_id == "unknown":
            chip_id = sanitize_chip_id(bundle.get("chip_id"))
        unit_id, unit_folder = unit_id_for(identity) if identity.get("stable_id") or identity.get("pci") or identity.get("kind") == "cpu" or identity.get("cpu_package") is not None else (
            bundle.get("unit_id") or "unknown-unit",
            sanitize_unit_id(bundle.get("unit_id") or "unknown-unit"),
        )
    except ValueError as exc:
        raise BundleError(str(exc)) from exc
    for label, value in (
        ("vendor", vendor),
        ("chip_id", chip_id),
        ("unit_id", unit_folder),
    ):
        _reject_traversal(value, label)
        if not SAFE_SEGMENT.match(str(value)):
            raise BundleError(f"unsafe {label} {value!r}")
    rel = f"chips/{vendor}/{chip_id}/records/{unit_folder}"
    _reject_traversal(rel, "derived_path")
    if not rel.startswith("chips/"):
        raise BundleError("derived path escaped chips/")
    return {
        "vendor": vendor,
        "chip_id": chip_id,
        "unit_id": unit_id,
        "unit_folder": unit_folder,
        "path": rel,
    }


def verify_submission_bundle(bundle, *, require_signature=True):
    verdict = verify_bundle(bundle, require_signature=require_signature)
    problems = list(verdict.get("problems") or [])
    if not problems:
        problems = list(validate_bundle(bundle, require_signature=require_signature))
    records = bundle.get("records") or []
    if isinstance(records, list) and len(records) > MAX_RECORDS:
        problems.append(f"too many records ({len(records)}; max {MAX_RECORDS})")
    try:
        derived = derive_record_path(bundle)
    except BundleError as exc:
        problems.append(str(exc))
        derived = None
    return {
        "ok": not problems,
        "problems": problems,
        "derived": derived,
    }
