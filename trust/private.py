"""Private mode: fully local runs and PII redaction.

``--private`` is required before a vendor runs AnyChip on unreleased
silicon. Nothing is uploaded. Device serials, hostnames, and usernames
are stripped from every record. Raw serials become serial hashes.
"""
from __future__ import annotations

import getpass
import os
import re
import socket
from pathlib import Path

from unit_variation.common import RAW_SERIAL_KEYS, hash_serial, looks_like_raw_serial_key

_PRIVATE = False

REDACTED = "[redacted]"
HOSTNAME_KEYS = (
    "hostname",
    "host_name",
    "host",
    "nodename",
    "fqdn",
    "computer_name",
    "machine_name",
)
USERNAME_KEYS = (
    "username",
    "user",
    "user_name",
    "login",
    "logname",
    "owner_user",
)
PATH_KEYS = (
    "home",
    "home_path",
    "cwd",
    "workdir",
    "path",
)


def activate_private():
    """Turn on private mode for this process."""
    global _PRIVATE
    _PRIVATE = True
    os.environ["ANYCHIP_PRIVATE"] = "1"
    return True


def is_private():
    if _PRIVATE:
        return True
    return os.environ.get("ANYCHIP_PRIVATE", "").strip() in ("1", "true", "yes")


def _local_secrets():
    """Collect local identifiers so they can be stripped from records."""
    secrets = []
    try:
        host = socket.gethostname()
        if host:
            secrets.append(host)
            short = host.split(".")[0]
            if short and short != host:
                secrets.append(short)
    except OSError:
        pass
    try:
        user = getpass.getuser()
        if user:
            secrets.append(user)
    except Exception:
        pass
    for key in ("USER", "LOGNAME", "USERNAME", "HOSTNAME"):
        value = os.environ.get(key)
        if value:
            secrets.append(value)
    home = os.environ.get("HOME") or str(Path.home())
    if home:
        secrets.append(home)
    # Longest first so /home/alice is replaced before alice.
    uniq = []
    seen = set()
    for item in sorted((s for s in secrets if s and len(str(s)) >= 2),
                       key=lambda s: len(str(s)), reverse=True):
        text = str(item)
        if text not in seen:
            seen.add(text)
            uniq.append(text)
    return uniq


def _redact_text(text, secrets):
    if not isinstance(text, str) or not text:
        return text
    out = text
    for secret in secrets:
        if secret and secret in out:
            out = out.replace(secret, REDACTED)
    # Unix home paths that still name a user directory.
    out = re.sub(r"/home/[^/\s]+", "/home/" + REDACTED, out)
    out = re.sub(r"/Users/[^/\s]+", "/Users/" + REDACTED, out)
    return out


def redact_record(obj, *, force=False):
    """Return a copy of ``obj`` with serials, hostnames, and usernames removed.

    Always hashes raw serial fields. Hostname / username / home-path
    redaction runs when private mode is on, or when ``force`` is true
    (public export).
    """
    private = force or is_private()
    secrets = _local_secrets() if private else []
    return _redact(obj, secrets=secrets, private=private)


def _redact(obj, *, secrets, private):
    if isinstance(obj, dict):
        cleaned = {}
        raw_serial = None
        for key, value in obj.items():
            lower = str(key).lower()
            if looks_like_raw_serial_key(key) or lower in (
                    "serial", "serial_number", "unique_id"):
                raw_serial = value
                continue
            if private and (lower in HOSTNAME_KEYS or lower in USERNAME_KEYS):
                cleaned[key] = REDACTED
                continue
            cleaned[key] = _redact(value, secrets=secrets, private=private)
        if raw_serial is not None and "serial_hash" not in cleaned:
            cleaned["serial_hash"] = hash_serial(raw_serial)
        elif raw_serial is not None and cleaned.get("serial_hash"):
            cleaned["serial_hash"] = hash_serial(cleaned["serial_hash"])
        if private:
            for key in list(cleaned):
                if str(key).lower() in PATH_KEYS and isinstance(cleaned[key], str):
                    cleaned[key] = _redact_text(cleaned[key], secrets)
        return cleaned
    if isinstance(obj, list):
        return [_redact(item, secrets=secrets, private=private) for item in obj]
    if private and isinstance(obj, str):
        return _redact_text(obj, secrets)
    return obj


def assert_no_pii(obj, *, extra_needles=None):
    """Raise ValueError if a hostname, username, or raw serial leaked."""
    blob = str(obj)
    problems = []
    secrets = _local_secrets()
    for secret in secrets:
        if secret and secret in blob and secret not in ("/",):
            # Allow the redaction token itself.
            if secret == REDACTED:
                continue
            problems.append("local identifier leaked")
            break
    if extra_needles:
        for needle in extra_needles:
            if needle and needle in blob:
                problems.append(f"forbidden value {needle!r} leaked")
    if isinstance(obj, dict):
        for key in RAW_SERIAL_KEYS:
            if key in obj:
                problems.append(f"raw serial field {key}")
    if problems:
        raise ValueError("; ".join(problems))
    return obj
