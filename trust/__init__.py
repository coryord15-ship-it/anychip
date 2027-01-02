"""Phase 10 trust, sharing, and vendor privacy.

Signed results use Ed25519 via the Python ``cryptography`` package.
Public submission bundles are versioned JSON. Private mode stays
fully local and redacts serials, hostnames, and usernames.

Imports stay lazy so a live battery can load ``trust.attribution``
without pulling ``cryptography`` into a torch-only virtualenv.

BLOCKED is not a status. Fixture files are labelled FIXTURE DATA.
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    "PRIVATE_ENV": ("trust.private", "PRIVATE_ENV"),
    "SCHEMA_ID": ("trust.schema", "SCHEMA_ID"),
    "canonical_dumps": ("trust.canonical", "canonical_dumps"),
    "export_bundle": ("trust.bundle", "export_bundle"),
    "generate_keypair": ("trust.keys", "generate_keypair"),
    "import_bundle": ("trust.bundle", "import_bundle"),
    "is_private": ("trust.private", "is_private"),
    "load_keypair": ("trust.keys", "load_keypair"),
    "public_key_id": ("trust.keys", "public_key_id"),
    "redact_obj": ("trust.private", "redact_obj"),
    "sha256_hex": ("trust.canonical", "sha256_hex"),
    "validate_bundle": ("trust.schema", "validate_bundle"),
    "verify_bundle": ("trust.bundle", "verify_bundle"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'trust' has no attribute {name!r}")
    module = importlib.import_module(target[0])
    value = getattr(module, target[1])
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
