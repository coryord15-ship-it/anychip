"""Canonical JSON and SHA-256 helpers for signed AnyChip records."""
from __future__ import annotations

import hashlib
import json


def canonical_dumps(obj):
    """Deterministic JSON: sorted keys, no extra whitespace, UTF-8."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def canonical_bytes(obj):
    return canonical_dumps(obj).encode("utf-8")


def sha256_hex(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    elif not isinstance(data, (bytes, bytearray)):
        data = canonical_bytes(data)
    return hashlib.sha256(data).hexdigest()


def sha256_id(data):
    return "sha256:" + sha256_hex(data)
