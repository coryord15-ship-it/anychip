"""Per-chip findings.json is the source; global ledger files are indexes."""
from __future__ import annotations

import json
from pathlib import Path

from chip_layout.paths import iter_chip_dirs, repo_root

LEDGER_NAME = "findings-ledger.json"
LEDGER_MD = "FINDINGS-LEDGER.md"
META_NAME = "chips/LEDGER-META.json"

# Original ledger order. New ids append after these.
ENTRY_ORDER = (
    "F-18669",
    "F-14828",
    "F-18669-46",
    "F-18669-48",
    "F-16616",
    "F-18474-r1",
    "F-18474-r2",
    "F-18474-workaround-reply",
    "F-30039",
    "F-28867",
    "F-33039",
    "F-211675",
    "F-36011",
    "F-5700-issue2",
    "F-lane-schism-pytorch",
    "F-lane-schism-triton",
    "F-18669-fp16tt2048",
)

CHIP_FOR_FINDING = {
    "F-5700-issue2": ("amd", "gfx1010"),
}


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
        fh.write("\n")


def chip_for_entry(entry):
    fid = (entry or {}).get("id")
    if fid in CHIP_FOR_FINDING:
        return CHIP_FOR_FINDING[fid]
    blob = json.dumps(entry or {}, ensure_ascii=False).lower()
    if "gfx1010" in blob or "5700" in blob:
        return ("amd", "gfx1010")
    if "gfx1036" in blob:
        return ("amd", "gfx1036")
    if "9900x3d" in blob and "gfx1201" not in blob and "9070" not in blob:
        return ("amd", "cpu-package-0")
    return ("amd", "gfx1201")


def split_ledger(root=None):
    """Write per-chip findings.json from the current global ledger."""
    root = Path(root) if root else repo_root()
    ledger = _read_json(root / LEDGER_NAME)
    meta = {
        "schema": ledger.get("schema"),
        "note": ledger.get("note"),
        "movement_window_days": ledger.get("movement_window_days"),
        "stack": ledger.get("stack"),
        "entry_order": [e.get("id") for e in ledger.get("entries") or []],
        "generated_index": LEDGER_NAME,
        "source": "chips/<vendor>/<chip-id>/findings.json",
    }
    _write_json(root / META_NAME, meta)
    buckets = {}
    for entry in ledger.get("entries") or []:
        key = chip_for_entry(entry)
        buckets.setdefault(key, []).append(entry)
    for vendor, chip_id, path in iter_chip_dirs(root):
        entries = buckets.get((vendor, chip_id), [])
        payload = {
            "schema": 1,
            "vendor": vendor,
            "chip_id": chip_id,
            "source": "per-chip findings; findings-ledger.json is a generated index",
            "entries": entries,
        }
        _write_json(path / "findings.json", payload)
    return buckets


def collect_entries(root=None):
    root = Path(root) if root else repo_root()
    found = {}
    extras = []
    for vendor, chip_id, path in iter_chip_dirs(root):
        findings_path = path / "findings.json"
        if not findings_path.is_file():
            continue
        data = _read_json(findings_path)
        for entry in data.get("entries") or []:
            fid = entry.get("id")
            if not fid:
                extras.append(entry)
                continue
            if fid in found:
                raise ValueError(f"duplicate finding id {fid}")
            found[fid] = entry
    return found, extras


def generate_index(root=None):
    """Rebuild findings-ledger.json from per-chip findings.json files."""
    root = Path(root) if root else repo_root()
    meta_path = root / META_NAME
    if meta_path.is_file():
        meta = _read_json(meta_path)
    else:
        existing = _read_json(root / LEDGER_NAME) if (root / LEDGER_NAME).is_file() else {}
        meta = {
            "schema": existing.get("schema", 1),
            "note": existing.get("note"),
            "movement_window_days": existing.get("movement_window_days", 7),
            "stack": existing.get("stack"),
            "entry_order": list(ENTRY_ORDER),
        }
    found, extras = collect_entries(root)
    order = list(meta.get("entry_order") or ENTRY_ORDER)
    entries = []
    seen = set()
    for fid in order:
        if fid in found:
            entries.append(found[fid])
            seen.add(fid)
    for fid, entry in found.items():
        if fid not in seen:
            entries.append(entry)
    entries.extend(extras)
    ledger = {
        "schema": meta.get("schema", 1),
        "note": meta.get("note"),
        "movement_window_days": meta.get("movement_window_days", 7),
        "stack": meta.get("stack"),
        "entries": entries,
        "generated_from": "chips/<vendor>/<chip-id>/findings.json",
    }
    _write_json(root / LEDGER_NAME, ledger)
    return ledger


def load_ledger(root=None):
    """Load the generated global index, rebuilding from per-chip files if needed."""
    root = Path(root) if root else repo_root()
    per_chip = list(iter_chip_dirs(root))
    has_source = any((path / "findings.json").is_file() for _v, _c, path in per_chip)
    index = root / LEDGER_NAME
    if has_source:
        found, _extras = collect_entries(root)
        if index.is_file():
            current = _read_json(index)
            current_ids = [e.get("id") for e in current.get("entries") or []]
            if set(current_ids) == set(found) and len(current_ids) == len(found):
                return current
        return generate_index(root)
    if index.is_file():
        return _read_json(index)
    raise FileNotFoundError("findings ledger missing")
