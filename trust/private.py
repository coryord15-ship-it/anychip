"""Private mode: fully local, redacts identifying strings."""
from __future__ import annotations

import getpass
import os
import socket
from pathlib import Path

PRIVATE_ENV = "ANYCHIP_PRIVATE"

RAW_SERIAL_KEYS = (
    "serial",
    "serial_number",
    "serialNumber",
    "SerialNumber",
    "unique_id",
    "uniqueId",
    "asic_serial",
    "board_serial",
)
HOST_KEYS = (
    "hostname",
    "host",
    "nodename",
    "fqdn",
    "machine_name",
)
USER_KEYS = (
    "username",
    "user",
    "user_name",
    "login",
    "owner_user",
)
REDACTED = "redacted"


def is_private(flag=False):
    if flag:
        return True
    value = os.environ.get(PRIVATE_ENV, "")
    return value.strip().lower() in ("1", "true", "yes", "on")


def enable_private():
    os.environ[PRIVATE_ENV] = "1"


def _local_needles():
    needles = []
    try:
        host = socket.gethostname()
        if host:
            needles.append(host)
            short = host.split(".")[0]
            if short and short != host:
                needles.append(short)
    except OSError:
        pass
    try:
        user = getpass.getuser()
        if user:
            needles.append(user)
    except Exception:
        pass
    home = str(Path.home())
    if home and home != "/":
        needles.append(home)
    # Longest first so /home/alice is replaced before alice.
    uniq = []
    for item in needles:
        if item and item not in uniq and item not in (REDACTED, "localhost"):
            uniq.append(item)
    uniq.sort(key=len, reverse=True)
    return uniq


def redact_text(text, needles=None):
    if text is None:
        return None
    out = str(text)
    for needle in needles if needles is not None else _local_needles():
        if needle and needle in out:
            out = out.replace(needle, REDACTED)
    return out


def redact_obj(obj, *, private=True):
    """Drop raw serials and redact hostname / username / home paths."""
    if not private:
        return obj
    needles = _local_needles()
    return _redact(obj, needles)


def _redact(obj, needles):
    if isinstance(obj, dict):
        cleaned = {}
        for key, value in obj.items():
            lowered = str(key)
            if lowered in RAW_SERIAL_KEYS:
                continue
            if lowered in HOST_KEYS or lowered in USER_KEYS:
                cleaned[key] = REDACTED if value not in (None, "") else value
                continue
            cleaned[key] = _redact(value, needles)
        return cleaned
    if isinstance(obj, list):
        return [_redact(item, needles) for item in obj]
    if isinstance(obj, str):
        return redact_text(obj, needles)
    return obj
