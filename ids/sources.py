"""Load allowlist and offline FIXTURE snapshots. No network in CI."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWLIST_PATH = Path(__file__).resolve().parent / "allowlist.json"
KNOWN_PATH = Path(__file__).resolve().parent / "known-devices.json"


def utc_date():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def load_allowlist(path=None):
    path = Path(path) if path else ALLOWLIST_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def load_known(path=None):
    path = Path(path) if path else KNOWN_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def source_allowed(allowlist, platform, source_id):
    plat = (allowlist.get("platforms") or {}).get(platform) or {}
    return source_id in (plat.get("sources") or [])


def fixture_dir(path=None):
    if path:
        return Path(path)
    return ROOT / "tests" / "fixtures" / "ids"


def load_snapshot(source_id, *, allowlist=None, fixtures=None):
    allowlist = allowlist or load_allowlist()
    meta = (allowlist.get("sources") or {}).get(source_id)
    if not meta:
        raise ValueError(f"source {source_id!r} is not in the allowlist")
    rel = meta.get("fixture")
    base = fixture_dir(fixtures)
    path = Path(rel)
    if not path.is_file():
        path = base / Path(rel).name
    if not path.is_file():
        raise FileNotFoundError(f"offline snapshot missing for {source_id}: {path}")
    text = path.read_text(encoding="utf-8")
    if "FIXTURE DATA" not in text and "FIXTURE" not in text:
        raise ValueError(f"{path}: snapshot must be labelled FIXTURE DATA")
    return {
        "source_id": source_id,
        "url": meta.get("url"),
        "title": meta.get("title"),
        "path": str(path),
        "text": text,
        "retrieval_date": utc_date(),
        "fixture": True,
        "label": "FIXTURE DATA - not a real measurement",
    }


def search_snapshot(snapshot, needle):
    needle = str(needle or "").strip().lower()
    if not needle:
        return None
    for line in snapshot["text"].splitlines():
        if needle in line.lower():
            return line.strip()
    return None
