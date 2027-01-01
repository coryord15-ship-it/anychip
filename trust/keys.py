"""Ed25519 key load / generate for AnyChip result signing.

Signing choice: Ed25519 through the Python ``cryptography`` package.

Why this format, not minisign or Sigstore:
- ``cryptography`` is a normal pip dependency and works offline.
- Private mode forbids network calls; Sigstore needs Fulcio/Rekor.
- minisign is a fine detached-signature tool, but it adds an external
  binary and a second on-disk format. The public bundle already carries
  the public key, key id, algorithm, and signature as JSON fields.
- Ed25519 signatures are 64 bytes, deterministic, and comparable
  across machines once the environment hash and result hash match.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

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

from trust.canonical import sha256_id

ALG = "ed25519"
DEFAULT_KEY_ENV = "ANYCHIP_SIGNING_KEY"


def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


def _unb64(text):
    return base64.b64decode(text.encode("ascii"))


def public_key_id(public_raw):
    if isinstance(public_raw, str):
        public_raw = _unb64(public_raw)
    return sha256_id(public_raw)


def generate_keypair():
    private = Ed25519PrivateKey.generate()
    private_raw = private.private_bytes(
        Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    public_raw = private.public_key().public_bytes(
        Encoding.Raw, PublicFormat.Raw)
    return {
        "alg": ALG,
        "private_key": _b64(private_raw),
        "public_key": _b64(public_raw),
        "public_key_id": public_key_id(public_raw),
    }


def keypair_from_seed(seed):
    """Deterministic keypair from 32 raw bytes. Fixture use only."""
    if isinstance(seed, str):
        seed = seed.encode("utf-8")
    if len(seed) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    private = Ed25519PrivateKey.from_private_bytes(seed)
    private_raw = private.private_bytes(
        Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    public_raw = private.public_key().public_bytes(
        Encoding.Raw, PublicFormat.Raw)
    return {
        "alg": ALG,
        "private_key": _b64(private_raw),
        "public_key": _b64(public_raw),
        "public_key_id": public_key_id(public_raw),
    }


def load_private(keypair):
    raw = _unb64(keypair["private_key"])
    return Ed25519PrivateKey.from_private_bytes(raw)


def load_public(public_key_b64):
    raw = _unb64(public_key_b64)
    return Ed25519PublicKey.from_public_bytes(raw)


def default_key_path():
    env = os.environ.get(DEFAULT_KEY_ENV)
    if env:
        return Path(env)
    return Path.home() / ".anychip" / "ed25519.json"


def write_keypair(path, keypair, *, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "alg": keypair["alg"],
        "private_key": keypair["private_key"],
        "public_key": keypair["public_key"],
        "public_key_id": keypair["public_key_id"],
    }
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.chmod(tmp, mode)
    os.replace(tmp, path)
    return path


def write_public_key(path, keypair):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "alg": keypair["alg"],
        "public_key": keypair["public_key"],
        "public_key_id": keypair["public_key_id"],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return path


def load_keypair(path=None):
    path = Path(path) if path else default_key_path()
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("alg") != ALG:
        raise ValueError(f"unsupported key alg {data.get('alg')!r}")
    if not data.get("private_key") or not data.get("public_key"):
        raise ValueError(f"keypair file {path} is missing key material")
    data["public_key_id"] = public_key_id(data["public_key"])
    return data


def load_or_create_keypair(path=None):
    path = Path(path) if path else default_key_path()
    if path.is_file():
        return load_keypair(path)
    keypair = generate_keypair()
    write_keypair(path, keypair)
    return keypair
