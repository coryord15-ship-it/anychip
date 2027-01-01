"""Canonical JSON and SHA-256 helpers for comparable, tamper-evident hashes."""
from __future__ import annotations

import hashlib
import json


def canonical_bytes(obj):
    """Return UTF-8 canonical JSON: sorted keys, compact separators."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")


def sha256_hex(data):
    """Return ``sha256:<64 lowercase hex>`` for bytes or a JSON-able object."""
    if not isinstance(data, (bytes, bytearray)):
        data = canonical_bytes(data)
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()
