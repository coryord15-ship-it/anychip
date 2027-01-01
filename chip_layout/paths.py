"""Resolve chip folders, unit folders, and legacy profiles/*.json paths."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

PROFILE_GFX1201 = "chips/amd/gfx1201/profile.json"
PROFILE_GFX1010 = "chips/amd/gfx1010/profile.json"
PROFILE_GFX1036 = "chips/amd/gfx1036/profile.json"
PROFILE_CPU = "chips/amd/cpu-package-0/profile.json"
PROFILE_COMBO = "chips/amd/cpu-igpu-9900/profile.json"

LEGACY_PROFILE_MAP = {
    "profiles/gfx1201.json": PROFILE_GFX1201,
    "profiles/gfx1010.json": PROFILE_GFX1010,
    "profiles/gfx1036.json": PROFILE_GFX1036,
    "profiles/cpu.json": PROFILE_CPU,
    "profiles/cpu+igpu9900.json": PROFILE_COMBO,
}

CHIP_ALIASES = {
    "gfx1201": ("amd", "gfx1201"),
    "rx-9070-xt": ("amd", "gfx1201"),
    "9070xt": ("amd", "gfx1201"),
    "gfx1010": ("amd", "gfx1010"),
    "rx-5700-xt": ("amd", "gfx1010"),
    "5700xt": ("amd", "gfx1010"),
    "gfx1036": ("amd", "gfx1036"),
    "igpu": ("amd", "gfx1036"),
    "cpu-package-0": ("amd", "cpu-package-0"),
    "cpu:package:0": ("amd", "cpu-package-0"),
    "9900x3d": ("amd", "cpu-package-0"),
    "cpu": ("amd", "cpu-package-0"),
    "cpu+igpu9900": ("amd", "cpu-igpu-9900"),
    "cpu-igpu-9900": ("amd", "cpu-igpu-9900"),
}

SAFE_ID = re.compile(r"[^A-Za-z0-9._+-]+")


class LegacyPathError(FileNotFoundError):
    """Old profiles/*.json path was used after the chips/ move."""


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent.parent
    if (here / "chips" / "LAYOUT.json").is_file() or (here / "specs").is_dir():
        return here
    return Path.cwd()


def load_layout(root=None):
    root = Path(root) if root else repo_root()
    path = root / "chips" / "LAYOUT.json"
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sanitize_unit_id(unit_id):
    text = str(unit_id or "").strip()
    if not text:
        raise ValueError("unit id is empty")
    text = text.replace(":", "_").replace("/", "_").replace("\\", "_")
    text = SAFE_ID.sub("_", text).strip("._")
    if not text or text in (".", "..") or ".." in text:
        raise ValueError(f"unsafe unit id {unit_id!r}")
    return text


def sanitize_chip_id(chip_id):
    text = str(chip_id or "").strip().lower()
    if not text:
        raise ValueError("chip id is empty")
    text = text.replace(":", "-").replace("/", "-")
    text = SAFE_ID.sub("-", text).strip("-")
    if not text or ".." in text:
        raise ValueError(f"unsafe chip id {chip_id!r}")
    return text


def sanitize_vendor(vendor):
    text = str(vendor or "unknown").strip().lower() or "unknown"
    text = SAFE_ID.sub("-", text).strip("-") or "unknown"
    if ".." in text:
        raise ValueError(f"unsafe vendor {vendor!r}")
    return text


def chip_dir(vendor, chip_id, root=None):
    root = Path(root) if root else repo_root()
    return root / "chips" / sanitize_vendor(vendor) / sanitize_chip_id(chip_id)


def profile_path(vendor, chip_id, root=None):
    return chip_dir(vendor, chip_id, root=root) / "profile.json"


def unit_dir(vendor, chip_id, unit_id, root=None):
    return chip_dir(vendor, chip_id, root=root) / "records" / sanitize_unit_id(unit_id)


def resolve_alias(chip_id):
    needle = str(chip_id or "").strip()
    if needle in CHIP_ALIASES:
        return CHIP_ALIASES[needle]
    lowered = needle.lower()
    if lowered in CHIP_ALIASES:
        return CHIP_ALIASES[lowered]
    return None


def find_chip(chip_id, root=None):
    """Return (vendor, chip_id, path) for a chip-id or alias."""
    root = Path(root) if root else repo_root()
    alias = resolve_alias(chip_id)
    if alias:
        vendor, cid = alias
        path = chip_dir(vendor, cid, root=root)
        return vendor, cid, path
    chips_root = root / "chips"
    if chips_root.is_dir():
        for vendor_dir in sorted(p for p in chips_root.iterdir() if p.is_dir()):
            cand = vendor_dir / sanitize_chip_id(chip_id)
            if cand.is_dir():
                return vendor_dir.name, cand.name, cand
            for child in vendor_dir.iterdir() if vendor_dir.is_dir() else []:
                if child.is_dir() and child.name.lower() == str(chip_id).lower():
                    return vendor_dir.name, child.name, child
    raise KeyError(f"unknown chip {chip_id!r}")


def resolve_profile(rel, root=None, *, missing_ok=False):
    """Resolve a profile path. Old profiles/*.json paths are shimmed.

    Raises LegacyPathError with the new path when the old file is gone
    and the new file is also missing.
    """
    root = Path(root) if root else repo_root()
    rel = str(rel).replace("\\", "/")
    mapped = LEGACY_PROFILE_MAP.get(rel, rel)
    new_path = root / mapped
    old_path = root / rel
    if new_path.is_file():
        return new_path
    if old_path.is_file() and rel == mapped:
        return old_path
    if missing_ok:
        return new_path
    if rel in LEGACY_PROFILE_MAP:
        raise LegacyPathError(
            f"{rel} moved to {mapped}. Use the chips/ path. "
            f"Old profiles/*.json files are no longer the measurement store."
        )
    raise FileNotFoundError(f"profile not found: {rel} (tried {mapped})")


def iter_chip_dirs(root=None):
    root = Path(root) if root else repo_root()
    chips_root = root / "chips"
    if not chips_root.is_dir():
        return
    for vendor_dir in sorted(p for p in chips_root.iterdir() if p.is_dir()):
        if vendor_dir.name.startswith("."):
            continue
        for chip in sorted(p for p in vendor_dir.iterdir() if p.is_dir()):
            yield vendor_dir.name, chip.name, chip


def iter_profile_paths(root=None):
    for _vendor, _chip, path in iter_chip_dirs(root=root):
        prof = path / "profile.json"
        if prof.is_file():
            yield prof
