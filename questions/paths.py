"""Locate committed catalog files, else fall back to fixtures."""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_CANDIDATES = (
    HERE.parent,
    Path.cwd(),
)

REAL_NAMES = (
    "FORMAT-ROSTER.md",
    "GRID-RULES.md",
    "QUEUE.md",
    "ideas.json",
    "fp8-2000-ideas.md",
)

# Type-neutral catalog home first. The old fp8-2000 path is a shim.
SEARCH_DIRS = (
    "",
    "campaigns/ideas-catalog",
    "campaigns/fp8-2000",
    "questions",
    "questions/catalog",
)


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    for cand in ROOT_CANDIDATES:
        if (cand / "dtype_registry.json").is_file():
            return cand
    return HERE.parent


def fixture_dir(root=None):
    root = Path(root) if root else repo_root()
    return root / "questions" / "fixtures"


def find_real_file(name, root=None):
    """Return the first committed catalog file, skipping fixtures/."""
    root = Path(root) if root else repo_root()
    fixture = fixture_dir(root).resolve()
    for rel in SEARCH_DIRS:
        path = (root / rel / name) if rel else (root / name)
        if not path.is_file():
            continue
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if fixture in resolved.parents or resolved.parent == fixture:
            continue
        return path
    return None


def find_fp8run_files(root=None):
    root = Path(root) if root else repo_root()
    found = []
    fixture = fixture_dir(root).resolve()
    for rel in SEARCH_DIRS:
        folder = (root / rel) if rel else root
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("fp8run-*.md")):
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if fixture in resolved.parents or resolved.parent == fixture:
                continue
            found.append(path)
    return found


def catalog_presence(root=None):
    root = Path(root) if root else repo_root()
    files = {name: find_real_file(name, root=root) for name in REAL_NAMES}
    files["fp8run"] = find_fp8run_files(root=root)
    ledger = find_real_file("LEDGER.md", root=root)
    if ledger is None:
        legacy = root / "campaigns" / "fp8-2000" / "LEDGER.md"
        ledger = legacy if legacy.is_file() else root / "campaigns" / "ideas-catalog" / "LEDGER.md"
    files["ledger"] = ledger
    files["ledger_present"] = ledger.is_file()
    files["ideas"] = files["ideas.json"] or files["fp8-2000-ideas.md"]
    files["real_catalog"] = bool(files["ideas"] and files["GRID-RULES.md"])
    return files
