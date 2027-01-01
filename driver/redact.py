"""Strip signing-key material from tool output.

Public keys, key ids, and signatures may appear. Private keys never do.
"""
from __future__ import annotations

SECRET_KEYS = frozenset({
    "private_key",
    "privateKey",
    "secret_key",
    "secret",
    "signing_key",
    "seed",
    "keypair",
})


def contains_secret(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key) in SECRET_KEYS:
                return True
            if contains_secret(value):
                return True
        return False
    if isinstance(obj, (list, tuple)):
        return any(contains_secret(item) for item in obj)
    return False


def redact_secrets(obj):
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if str(key) in SECRET_KEYS:
                continue
            out[key] = redact_secrets(value)
        return out
    if isinstance(obj, list):
        return [redact_secrets(item) for item in obj]
    if isinstance(obj, tuple):
        return [redact_secrets(item) for item in obj]
    return obj
