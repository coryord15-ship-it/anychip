"""Locate committed data from a checkout or from an installed wheel."""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _packaged_root():
    try:
        from importlib.resources import files
        root = Path(str(files("anychip_data")))
    except Exception:
        return None
    if (root / "specs" / "index.json").is_file():
        return root
    return None


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    for cand in (HERE, Path.cwd()):
        if (cand / "specs" / "index.json").is_file():
            return cand
    packaged = _packaged_root()
    if packaged is not None:
        return packaged
    return HERE


def data_path(*parts):
    return repo_root().joinpath(*parts)
