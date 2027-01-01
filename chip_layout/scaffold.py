"""Scaffold chips/<vendor>/<chip-id>/ from LAYOUT.json and inventory."""
from __future__ import annotations

import json
from pathlib import Path

from chip_layout.coverage import coverage_for_chip, format_coverage
from chip_layout.identity import identity_facts
from chip_layout.paths import chip_dir, repo_root, sanitize_unit_id
from chip_layout.settings import write_settings
from inventory.collect import collect_inventory
from inventory.select import resolve_selection
from unit_variation.privacy import hash_inventory_stable_id, new_public_unit_id


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
        fh.write("\n")


def _readme(facts):
    lines = [
        f"# {facts['vendor']}/{facts['chip_id']}",
        "",
        "Identity for this chip folder. chip-id is a hardware ID, never a",
        "marketing name.",
        "",
        f"- Vendor: `{facts['vendor']}`",
        f"- chip-id: `{facts['chip_id']}`",
        f"- chip-id source: `{facts['chip_id_source']}` (`{facts['chip_id_raw']}`)",
        f"- Family: `{facts['family']}`",
        f"- Arch: `{facts.get('arch')}`",
        f"- PCI: `{facts.get('pci')}`",
        f"- PCI vendor:device: `{facts.get('vendor_id')}:{facts.get('device_id')}`",
        f"- Public unit id (this unit): `{facts.get('public_unit_id') or facts.get('unit_id')}`",
        f"- Adapter name (not the chip-id): `{facts.get('name')}`",
        "",
        "## How identified",
        "",
        "Facts come from `anychip inventory` (adapters + sysfs). Provenance:",
        "",
        "```json",
        json.dumps(facts.get("provenance") or {}, indent=2, sort_keys=True),
        "```",
        "",
        "Unknown chips keep family `unknown` until `anychip ids resolve`",
        "fills it.",
        "",
    ]
    return "\n".join(lines)


def _profile_skeleton(facts):
    kind = "cpu" if (facts.get("class") == "cpu") else "gpu"
    return {
        "device": facts["chip_id"],
        "kind": kind,
        "vendor": facts["vendor"],
        "adapter": "inventory",
        "family": facts["family"],
        "source": "chip init skeleton; cells stay unknown until measured",
        "cells": {},
        "identity": {
            "chip_id": facts["chip_id"],
            "chip_id_source": facts["chip_id_source"],
            "unit_id": facts.get("public_unit_id") or facts["unit_id"],
        },
    }


def pick_device(inventory, device=None):
    devices = list(inventory.get("devices") or [])
    if not devices:
        raise ValueError("inventory listed no devices")
    if device:
        selection = resolve_selection(inventory, device=device)
        if selection.get("missing") or not selection.get("selected"):
            raise ValueError(f"unknown device {device!r}")
        return selection["selected"][0]
    available = [d for d in devices if d.get("status") == "available"]
    pool = available or devices
    dgpus = [d for d in pool if d.get("class") == "dgpu"]
    if len(dgpus) == 1:
        return dgpus[0]
    if len(pool) == 1:
        return pool[0]
    lines = [
        "several devices found; pass --device with a stable id or alias",
        "detected:",
    ]
    for dev in pool:
        aliases = ",".join(str(a) for a in (dev.get("aliases") or []) if a)
        stable = dev.get("stable_id") or dev.get("name") or "unknown"
        if aliases:
            lines.append(f"  {stable}  aliases={aliases}")
        else:
            lines.append(f"  {stable}")
    lines.append("list them with: anychip inventory")
    raise ValueError("\n".join(lines))


def _existing_unit_folder(folder, facts, picked):
    records = folder / "records"
    if not records.is_dir():
        return None
    legacy = facts.get("unit_folder")
    stable_hash = hash_inventory_stable_id(
        picked.get("stable_id") or facts.get("stable_id"))
    for unit in sorted(p for p in records.iterdir() if p.is_dir()):
        if legacy and unit.name == legacy:
            return unit
        unit_json = unit / "unit.json"
        if not unit_json.is_file():
            continue
        try:
            import json
            data = json.loads(unit_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if stable_hash and data.get("inventory_stable_id_hash") == stable_hash:
            return unit
        if data.get("unit_id") == facts.get("unit_id"):
            return unit
    return None


def init_chip(*, device=None, fixtures=None, root=None, dry_run=False):
    root = Path(root) if root else repo_root()
    inventory = collect_inventory(fixtures=fixtures)
    picked = pick_device(inventory, device=device)
    facts = identity_facts(picked)
    vendor = facts["vendor"]
    chip_id = facts["chip_id"]
    folder = chip_dir(vendor, chip_id, root=root)
    existed = folder.is_dir() and (folder / "profile.json").is_file()
    existing_unit = _existing_unit_folder(folder, facts, picked) if existed else None
    if existing_unit is not None:
        public_unit_id = existing_unit.name
        public_folder = existing_unit.name
        try:
            import json
            meta = json.loads((existing_unit / "unit.json").read_text(encoding="utf-8"))
            public_unit_id = meta.get("unit_id") or public_unit_id
        except (OSError, ValueError, FileNotFoundError):
            pass
    else:
        public_unit_id = new_public_unit_id()
        public_folder = sanitize_unit_id(public_unit_id)
    facts = dict(facts)
    facts["public_unit_id"] = public_unit_id
    facts["unit_folder"] = public_folder
    unit_folder = folder / "records" / public_folder
    created = []
    unit_created = False
    if dry_run:
        coverage = coverage_for_chip(chip_id, root=root) if existed else None
        return {
            "dry_run": True,
            "existed": existed,
            "vendor": vendor,
            "chip_id": chip_id,
            "unit_id": facts.get("public_unit_id") or facts["unit_id"],
            "path": str(folder.relative_to(root)),
            "facts": facts,
            "coverage": coverage,
        }
    if not existed:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "records").mkdir(exist_ok=True)
        readme = folder / "README.md"
        if not readme.is_file():
            readme.write_text(_readme(facts), encoding="utf-8")
            created.append("README.md")
        profile = folder / "profile.json"
        if not profile.is_file():
            _write_json(profile, _profile_skeleton(facts))
            created.append("profile.json")
        findings = folder / "findings.json"
        if not findings.is_file():
            _write_json(findings, {
                "schema": 1,
                "vendor": vendor,
                "chip_id": chip_id,
                "source": "per-chip findings; findings-ledger.json is a generated index",
                "entries": [],
            })
            created.append("findings.json")
        settings = folder / "SETTINGS-AND-SUGGESTIONS.md"
        if write_settings(settings, vendor, chip_id):
            created.append("SETTINGS-AND-SUGGESTIONS.md")
    if not unit_folder.is_dir():
        unit_folder.mkdir(parents=True, exist_ok=True)
        _write_json(unit_folder / "unit.json", {
            "unit_id": public_unit_id,
            "unit_folder": public_folder,
            "chip_id": chip_id,
            "vendor": vendor,
            "inventory_stable_id_hash": hash_inventory_stable_id(
                picked.get("stable_id")),
            "inventory": {
                "arch": picked.get("arch"),
                "class": picked.get("class"),
                "family": facts["family"],
            },
            "settings_id": None,
            "note": (
                "Unit folder created by chip init. Public unit_id is random/"
                "anonymized. Measurement records land here."
            ),
        })
        created.append(f"records/{public_folder}/")
        unit_created = True
    coverage = coverage_for_chip(chip_id, root=root) if existed else None
    result = {
        "existed": existed,
        "created_chip_folder": not existed,
        "created_unit_folder": unit_created,
        "vendor": vendor,
        "chip_id": chip_id,
        "family": facts["family"],
        "unit_id": public_unit_id,
        "unit_folder": public_folder,
        "path": str(folder.relative_to(root)),
        "created": created,
        "facts": facts,
        "coverage": coverage,
        "note": (
            "chip folder already existed; only records/<unit-id>/ was added"
            if existed else
            "created chips/<vendor>/<chip-id>/ from LAYOUT.json"
        ),
    }
    if coverage:
        result["coverage_text"] = format_coverage(coverage)
    return result
