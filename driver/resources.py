"""MCP resources for ROADMAP.md and RUNBOOK.md."""
from __future__ import annotations

import os
from pathlib import Path

RESOURCE_FILES = (
    ("anychip://LEARNING.md", "LEARNING.md",
     "Beginner guide: folder structure, posting, CI, AI steps"),
    ("anychip://LAYOUT.json", "chips/LAYOUT.json",
     "Machine-readable chips/ folder and required-record schema"),
    ("anychip://ROADMAP.md", "ROADMAP.md", "Living AnyChip roadmap"),
    ("anychip://RUNBOOK.md", "RUNBOOK.md",
     "Fixed detect-plan-run-verify-report-submit sequence"),
)


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent


def list_resources():
    rows = []
    root = repo_root()
    for uri, name, description in RESOURCE_FILES:
        path = root / name
        rows.append({
            "uri": uri,
            "name": name,
            "description": description,
            "mimeType": (
                "application/json" if name.endswith(".json") else "text/markdown"
            ),
            "exists": path.is_file(),
        })
    return rows


def read_resource(uri):
    root = repo_root()
    for resource_uri, name, _description in RESOURCE_FILES:
        if uri in (resource_uri, name, f"file://{name}"):
            path = root / name
            if not path.is_file():
                return {
                    "uri": resource_uri,
                    "mimeType": "text/markdown",
                    "text": (
                        f"{name} is not present on this checkout. "
                        "RUNBOOK.md is required for Phase 14; ROADMAP.md "
                        "is served when the file exists."
                    ),
                    "exists": False,
                }
            return {
                "uri": resource_uri,
                "mimeType": (
                    "application/json" if name.endswith(".json")
                    else "text/markdown"
                ),
                "text": path.read_text(encoding="utf-8"),
                "exists": True,
            }
    raise KeyError(f"unknown resource {uri!r}")
