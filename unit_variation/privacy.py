"""Public-record privacy checks for chips/ data.

Unit IDs in public records are random/anonymized for new units.
Serial numbers, hostnames, usernames, and emails are rejected.
Existing PCI-based unit folders stay valid: a PCI address is not a
serial, hostname, username, or email.
"""
from __future__ import annotations

import hashlib
import re
import secrets

from unit_variation.common import RAW_SERIAL_KEYS

PUBLIC_UNIT_ID_RE = re.compile(r"^unit_[0-9a-f]{16}$")
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
HOST_KEYS = (
    "hostname",
    "host",
    "nodename",
    "fqdn",
    "machine_name",
    "computer_name",
)
USER_KEYS = (
    "username",
    "user_name",
    "login",
    "owner_user",
    "email",
    "e-mail",
    "mail",
)
FORBIDDEN_KEYS = tuple(dict.fromkeys(
    list(RAW_SERIAL_KEYS) + list(HOST_KEYS) + list(USER_KEYS)
))


def new_public_unit_id():
    """Random public unit id. Never derived from a serial or hostname."""
    return "unit_" + secrets.token_hex(8)


def hash_inventory_stable_id(stable_id):
    if not stable_id:
        return None
    digest = hashlib.sha256(str(stable_id).encode("utf-8")).hexdigest()
    return "sha256:" + digest


def looks_like_public_unit_id(unit_id):
    return bool(PUBLIC_UNIT_ID_RE.match(str(unit_id or "")))


def _walk(obj, path, problems):
    if isinstance(obj, dict):
        for key, value in obj.items():
            here = f"{path}.{key}" if path else str(key)
            if str(key) in FORBIDDEN_KEYS:
                problems.append(
                    f"{here}: public records must not contain {key}")
            _walk(value, here, problems)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _walk(item, f"{path}[{i}]", problems)
    elif isinstance(obj, str):
        if EMAIL_RE.search(obj):
            problems.append(f"{path}: email address is forbidden in public records")


def scan_public_blob(obj, *, path="record"):
    problems = []
    _walk(obj, path, problems)
    return problems


def scan_public_text(text, *, path="file"):
    problems = []
    if not text:
        return problems
    if EMAIL_RE.search(text):
        problems.append(f"{path}: email address is forbidden in public records")
    lowered = text.lower()
    for key in ("serial_number", "hostname:", "username:"):
        if key in lowered:
            problems.append(
                f"{path}: public records must not contain {key.rstrip(':')}")
    return problems


def scan_unit_id(unit_id, *, path="unit_id"):
    problems = []
    text = str(unit_id or "")
    if not text:
        problems.append(f"{path}: unit id is empty")
        return problems
    if EMAIL_RE.search(text) or "@" in text:
        problems.append(f"{path}: unit id must not be an email")
    lowered = text.lower()
    for token in ("hostname", "username", "serial"):
        if token in lowered:
            problems.append(
                f"{path}: unit id must not contain {token}")
    return problems
