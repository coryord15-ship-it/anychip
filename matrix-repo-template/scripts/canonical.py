"""Canonical JSON + SHA-256. Copied from AnyChip trust.canonical."""
from __future__ import annotations

import hashlib
import json


def canonical_bytes(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")


def sha256_hex(data):
    if not isinstance(data, (bytes, bytearray)):
        data = canonical_bytes(data)
    return "sha256:" + hashlib.sha256(data).hexdigest()
