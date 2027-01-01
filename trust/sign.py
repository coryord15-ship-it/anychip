"""Ed25519 sign and verify via the Python ``cryptography`` package.

Choice: Ed25519 through ``cryptography``, not minisign or sigstore.

* Private mode must work with zero network. Sigstore keyless signing
  talks to Fulcio and Rekor, so it cannot be the private-mode path.
* Minisign is a separate binary; CI and vendor laptops may not have it.
* ``cryptography`` is a standard, audited Python package. Ed25519 is
  deterministic, compact, and JSON-native (hex public key, base64
  signature). Results from different machines stay comparable because
  the signed payload is the pair of SHA-256 hashes, not a host-specific
  encoding.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

from trust.canonical import canonical_bytes, sha256_hex

SIGNING_ALG = "ed25519"
SIGNED_FIELDS = ("schema", "environment_hash", "result_hash")


def generate_keypair():
    """Return ``{alg, private_key, public_key, public_key_id}`` hex/base fields."""
    private = Ed25519PrivateKey.generate()
    public = private.public_key()
    priv_bytes = private.private_bytes(
        Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    pub_bytes = public.public_bytes(Encoding.Raw, PublicFormat.Raw)
    pub_hex = pub_bytes.hex()
    return {
        "alg": SIGNING_ALG,
        "private_key": priv_bytes.hex(),
        "public_key": pub_hex,
        "public_key_id": sha256_hex(pub_bytes),
    }


def load_keypair(path):
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("alg") not in (None, SIGNING_ALG):
        raise ValueError(f"unsupported key alg {data.get('alg')!r}")
    if not data.get("private_key") or not data.get("public_key"):
        raise ValueError("key file must carry private_key and public_key")
    data.setdefault("public_key_id", sha256_hex(bytes.fromhex(data["public_key"])))
    data["alg"] = SIGNING_ALG
    return data


def write_keypair(path, keypair):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "alg": SIGNING_ALG,
        "private_key": keypair["private_key"],
        "public_key": keypair["public_key"],
        "public_key_id": keypair["public_key_id"],
        "note": "AnyChip Ed25519 signing key. Keep the private key off shared disks.",
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return path


def _private_from_hex(hex_key):
    raw = bytes.fromhex(hex_key)
    return Ed25519PrivateKey.from_private_bytes(raw)


def _public_from_hex(hex_key):
    raw = bytes.fromhex(hex_key)
    return Ed25519PublicKey.from_public_bytes(raw)


def signed_payload(bundle):
    return {
        "schema": bundle.get("schema"),
        "environment_hash": bundle.get("environment_hash"),
        "result_hash": bundle.get("result_hash"),
    }


def sign_bundle(bundle, keypair):
    """Attach an Ed25519 signature over the environment and result hashes."""
    payload = signed_payload(bundle)
    message = canonical_bytes(payload)
    private = _private_from_hex(keypair["private_key"])
    signature = private.sign(message)
    bundle = dict(bundle)
    bundle["signature"] = {
        "alg": SIGNING_ALG,
        "public_key": keypair["public_key"],
        "public_key_id": keypair.get("public_key_id")
        or sha256_hex(bytes.fromhex(keypair["public_key"])),
        "value": base64.b64encode(signature).decode("ascii"),
        "signed_fields": list(SIGNED_FIELDS),
        "payload": payload,
    }
    submitter = dict(bundle.get("submitter") or {})
    submitter["public_key"] = keypair["public_key"]
    submitter["public_key_id"] = bundle["signature"]["public_key_id"]
    bundle["submitter"] = submitter
    return bundle


def verify_bundle(bundle, *, environment=None, records=None, samples=None):
    """Verify hashes and the Ed25519 signature. Returns a result dict."""
    from trust.bundle import result_hash_for
    from trust.environment import environment_hash

    problems = []
    env = environment if environment is not None else bundle.get("environment")
    recs = records if records is not None else bundle.get("records")
    samps = samples if samples is not None else bundle.get("samples")
    if env is None:
        problems.append("environment missing")
        computed_env = None
    else:
        computed_env = environment_hash(env)
        if bundle.get("environment_hash") != computed_env:
            problems.append("environment_hash mismatch")
    computed_result = result_hash_for(recs or [], samps or [])
    if bundle.get("result_hash") != computed_result:
        problems.append("result_hash mismatch")
    sig = bundle.get("signature") or {}
    if sig.get("alg") != SIGNING_ALG:
        problems.append("signature alg must be ed25519")
    public_hex = sig.get("public_key") or (bundle.get("submitter") or {}).get(
        "public_key")
    value = sig.get("value")
    if not public_hex or not value:
        problems.append("signature missing")
        return {
            "ok": False,
            "problems": problems,
            "environment_hash": computed_env,
            "result_hash": computed_result,
        }
    payload = signed_payload(bundle)
    if sig.get("payload") and sig.get("payload") != payload:
        problems.append("signature payload does not match bundle hashes")
    try:
        public = _public_from_hex(public_hex)
        public.verify(base64.b64decode(value), canonical_bytes(payload))
    except (InvalidSignature, ValueError, TypeError) as exc:
        problems.append(f"signature verification failed: {exc}")
    expected_id = sha256_hex(bytes.fromhex(public_hex))
    if sig.get("public_key_id") and sig.get("public_key_id") != expected_id:
        problems.append("public_key_id mismatch")
    return {
        "ok": not problems,
        "problems": problems,
        "environment_hash": computed_env,
        "result_hash": computed_result,
        "public_key_id": expected_id,
        "alg": SIGNING_ALG,
    }
