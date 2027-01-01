"""Counting basis, sclk stamp, and boundary fields on inventory records."""
from __future__ import annotations

from adapters.base import boundary, utc_date
from trust.counting import COUNTING_BASIS, COUNTING_BASIS_ID, mac_table


def stamp_record(record, *, sclk_stamp=None, adapter="inventory"):
    rec = dict(record)
    rec.setdefault("counting_basis", COUNTING_BASIS)
    rec.setdefault("counting_basis_id", COUNTING_BASIS_ID)
    rec.setdefault("mac_table", mac_table())
    if "sclk_stamp" not in rec:
        rec["sclk_stamp"] = sclk_stamp
    bound = dict(rec.get("boundary") or {})
    base = boundary(
        device=rec.get("stable_id") or rec.get("name"),
        adapter=adapter,
        vendor=rec.get("vendor"),
        driver=rec.get("driver"),
    )
    for key, value in base.items():
        bound.setdefault(key, value)
    bound.setdefault("sclk_stamp", rec.get("sclk_stamp"))
    bound.setdefault("os", bound.get("platform"))
    bound.setdefault("date", utc_date())
    rec["boundary"] = bound
    return rec
