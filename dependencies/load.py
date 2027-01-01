"""Load and lightly validate the C6 dependency manifest."""
from __future__ import annotations

import json
import os
from pathlib import Path

SCHEMA_ID = "anychip.dependencies.manifest.v1"


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent


def manifest_path(root=None):
    return (Path(root) if root else repo_root()) / "dependencies" / "manifest.json"


def schema_path(root=None):
    return (Path(root) if root else repo_root()) / "dependencies" / "schema.json"


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_manifest(root=None):
    data = load_json(manifest_path(root))
    problems = validate_manifest(data)
    if problems:
        raise ValueError("manifest invalid: " + "; ".join(problems))
    return data


def validate_manifest(data):
    problems = []
    if not isinstance(data, dict):
        return ["manifest is not an object"]
    if data.get("schema") != SCHEMA_ID:
        problems.append(f"schema must be {SCHEMA_ID}")
    for key in ("measured_stack", "pin_policy", "joe_c6_pass", "entries", "lanes"):
        if not data.get(key):
            problems.append(f"missing {key}")
    lanes = data.get("lanes") or {}
    if "pinned" not in lanes or "latest" not in lanes:
        problems.append("lanes must include pinned and latest")
    entries = data.get("entries") or []
    seen = set()
    orders = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            problems.append(f"entries[{i}] is not an object")
            continue
        eid = entry.get("id")
        if not eid:
            problems.append(f"entries[{i}] missing id")
        elif eid in seen:
            problems.append(f"duplicate id {eid}")
        seen.add(eid)
        if entry.get("pin_status") not in ("pinned", "unpinned"):
            problems.append(f"{eid}: pin_status must be pinned or unpinned")
        if entry.get("pin_status") == "pinned" and not entry.get("version"):
            problems.append(f"{eid}: pinned entry needs a version")
        if entry.get("pin_status") == "unpinned" and entry.get("version"):
            problems.append(f"{eid}: unpinned entry must not invent a version")
        if entry.get("latest_status") not in ("tracked", "needs-watch"):
            problems.append(f"{eid}: latest_status must be tracked or needs-watch")
        if entry.get("latest_status") == "tracked" and not entry.get("latest_version"):
            problems.append(f"{eid}: tracked latest lane needs latest_version")
        if entry.get("latest_status") == "needs-watch" and entry.get("latest_version"):
            problems.append(f"{eid}: needs-watch latest lane must not invent a version")
        if not entry.get("evidence"):
            problems.append(f"{eid}: evidence is required")
        if not entry.get("upstream"):
            problems.append(f"{eid}: upstream link is required")
        orders.append(entry.get("run_order"))
    if orders and orders != sorted(o for o in orders if isinstance(o, int)):
        problems.append("entries must be listed in run_order")
    blob = json.dumps(data)
    if "BLOCKED" in blob:
        problems.append("BLOCKED is not a manifest status")
    return problems
