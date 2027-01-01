"""Ed25519 sign and verify over canonical AnyChip payloads."""
from __future__ import annotations

import base64

from cryptography.exceptions import InvalidSignature

from trust.canonical import canonical_bytes
from trust.keys import ALG, load_private, load_public, public_key_id


def sign_payload(keypair, payload):
    private = load_private(keypair)
    signature = private.sign(canonical_bytes(payload))
    return {
        "alg": ALG,
        "public_key": keypair["public_key"],
        "public_key_id": keypair.get("public_key_id")
        or public_key_id(keypair["public_key"]),
        "value": base64.b64encode(signature).decode("ascii"),
    }


def verify_payload(payload, signature):
    if not isinstance(signature, dict):
        return False, "signature missing"
    if signature.get("alg") != ALG:
        return False, f"unsupported signature alg {signature.get('alg')!r}"
    public_b64 = signature.get("public_key")
    value = signature.get("value")
    if not public_b64 or not value:
        return False, "signature public_key or value missing"
    expected_id = public_key_id(public_b64)
    if signature.get("public_key_id") and signature["public_key_id"] != expected_id:
        return False, "public_key_id does not match public_key"
    try:
        public = load_public(public_b64)
        public.verify(base64.b64decode(value.encode("ascii")),
                      canonical_bytes(payload))
    except (InvalidSignature, ValueError, TypeError) as exc:
        return False, f"signature verification failed: {exc}"
    return True, "ok"
