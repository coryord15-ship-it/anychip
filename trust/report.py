"""Feed imported signed submissions into the local report card.

Imported numbers are shown in a Trust section. Existing measured
report-card cells are left unchanged.
"""
from __future__ import annotations

from trust.bundle import load_imported
from trust.sign import verify_bundle
from unit_variation.common import sku_id_for_device

TRUST_INTRO = (
    "Fed from Phase 10 signed submission bundles (`anychip export --sign`, "
    "`anychip import`). Each imported bundle carries an environment hash "
    "and a result hash signed with Ed25519. Tampered bundles fail "
    "verification and are not treated as measurements. Existing measured "
    "cells on this card are unchanged. Fixture imports stay off the "
    "default card."
)


def trust_section(spec, *, root=None, imported=None, allow_fixture=False):
    spec = spec or {}
    sku_id = spec.get("sku_id") or sku_id_for_device(spec.get("arch"))
    bundles = imported if imported is not None else load_imported(
        sku_id, root=root)
    rows = []
    accepted = []
    for bundle in bundles:
        if bundle.get("fixture") and not allow_fixture:
            continue
        if "FIXTURE DATA" in str(bundle.get("label") or "") and not allow_fixture:
            continue
        verification = bundle.get("verification")
        if bundle.get("signature"):
            verification = verify_bundle(bundle)
        ok = bool(verification and verification.get("ok"))
        accepted.append(bundle)
        rows.append({
            "id": bundle.get("bundle_id"),
            "label": bundle.get("bundle_id"),
            "measured": bundle.get("result_hash") if ok else None,
            "unit": None,
            "verdict": "UNVERIFIED" if not ok else "UNVERIFIED",
            "evidence": None,
            "note": (
                f"signature={'ok' if ok else 'failed'}; "
                f"environment_hash={bundle.get('environment_hash')}; "
                f"records={len(bundle.get('records') or [])}; "
                f"samples={len(bundle.get('samples') or [])}"
            ),
            "environment_hash": bundle.get("environment_hash"),
            "result_hash": bundle.get("result_hash"),
            "verified": ok,
        })
    if not rows:
        rows.append({
            "id": "imported_bundles",
            "label": "Imported signed bundles",
            "measured": None,
            "unit": None,
            "verdict": "UNVERIFIED",
            "evidence": None,
            "note": (
                "No signed submission imported for this SKU. "
                "Run `anychip export --sign` and `anychip import`."
            ),
            "verified": False,
        })
    return {
        "title": "Trust / signed results",
        "sku_id": sku_id,
        "intro": TRUST_INTRO,
        "rows": rows,
        "bundles": [
            {
                "bundle_id": b.get("bundle_id"),
                "environment_hash": b.get("environment_hash"),
                "result_hash": b.get("result_hash"),
                "n_records": len(b.get("records") or []),
                "n_samples": len(b.get("samples") or []),
            }
            for b in accepted
        ],
        "live": bool(accepted),
    }
