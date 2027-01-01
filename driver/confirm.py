"""Human-confirmation tokens for hang / destructive tests.

The MCP server cannot issue these tokens. A human runs
``anychip confirm`` on a local terminal; the one-time code is printed
there. Tokens are stored as SHA-256 hashes, expire, and are consumed
on first successful use.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sys
import time
from pathlib import Path

TOKEN_TTL_S = 600
ACTIONS = ("destructive", "hang", "allow-destructive")


def confirm_dir():
    env = os.environ.get("ANYCHIP_CONFIRM_DIR")
    if env:
        return Path(env)
    return Path.home() / ".anychip" / "confirm"


def _hash_token(token):
    return hashlib.sha256(str(token).encode("utf-8")).hexdigest()


def _store_path():
    return confirm_dir() / "tokens.json"


def _load_store():
    path = _store_path()
    if not path.is_file():
        return {"tokens": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"tokens": []}
    if not isinstance(data, dict):
        return {"tokens": []}
    data.setdefault("tokens", [])
    return data


def _save_store(data):
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    return path


def _purge(store, now=None):
    now = time.time() if now is None else now
    kept = []
    for row in store.get("tokens") or []:
        if row.get("used"):
            continue
        if float(row.get("expires_at") or 0) < now:
            continue
        kept.append(row)
    store["tokens"] = kept
    return store


def issue_human_token(action="destructive", *, stream=None, now=None,
                      require_tty=True):
    """Issue a one-time code. Prints it to the local terminal.

    MCP handlers must not call this function.
    """
    action = str(action or "destructive")
    if action not in ACTIONS:
        raise ValueError(f"unknown confirmation action {action!r}")
    stream = sys.stderr if stream is None else stream
    allow_non_tty = os.environ.get("ANYCHIP_CONFIRM_ALLOW_NON_TTY") == "1"
    if require_tty and not allow_non_tty and not sys.stdin.isatty():
        raise RuntimeError(
            "confirmation codes are issued only on a local terminal; "
            "the MCP server cannot self-issue them")
    token = secrets.token_hex(4)
    now = time.time() if now is None else now
    store = _purge(_load_store(), now=now)
    store["tokens"].append({
        "action": action,
        "token_hash": _hash_token(token),
        "created_at": now,
        "expires_at": now + TOKEN_TTL_S,
        "used": False,
    })
    _save_store(store)
    stream.write(
        "AnyChip human confirmation\n"
        f"action: {action}\n"
        f"one-time code: {token}\n"
        "This code expires in 10 minutes and can be used once.\n"
        "Paste it to the AI only after you approve the destructive step.\n"
        "The MCP server cannot print or mint this code.\n"
    )
    stream.flush()
    return token


def consume_token(token, action="destructive", *, now=None):
    """Consume a one-time token. Returns True on success."""
    if not token:
        return False
    action = str(action or "destructive")
    now = time.time() if now is None else now
    store = _purge(_load_store(), now=now)
    digest = _hash_token(token)
    matched = False
    for row in store.get("tokens") or []:
        if row.get("used"):
            continue
        if row.get("token_hash") != digest:
            continue
        if row.get("action") not in (action, "destructive", "allow-destructive"):
            continue
        row["used"] = True
        matched = True
        break
    _save_store(store)
    return matched


def require_token(token, action="destructive"):
    if consume_token(token, action=action):
        return True
    raise PermissionError(
        "destructive/hang tests need a one-time human-confirmation token "
        "from `anychip confirm` on the local terminal; the MCP tool "
        "cannot self-issue that token")
