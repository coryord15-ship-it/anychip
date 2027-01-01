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
        f"- Inventory stable id (this unit): `{facts.get('unit_id')}`",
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
            "unit_id": facts["unit_id"],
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
    raise ValueError(
        "several devices found; pass --device with a stable id or alias"
    )


def init_chip(*, device=None, fixtures=None, root=None, dry_run=False):
    root = Path(root) if root else repo_root()
    inventory = collect_inventory(fixtures=fixtures)
    picked = pick_device(inventory, device=device)
    facts = identity_facts(picked)
    vendor = facts["vendor"]
    chip_id = facts["chip_id"]
    folder = chip_dir(vendor, chip_id, root=root)
    unit_folder = folder / "records" / facts["unit_folder"]
    existed = folder.is_dir() and (folder / "profile.json").is_file()
    created = []
    unit_created = False
    if dry_run:
        coverage = coverage_for_chip(chip_id, root=root) if existed else None
        return {
            "dry_run": True,
            "existed": existed,
            "vendor": vendor,
            "chip_id": chip_id,
            "unit_id": facts["unit_id"],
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
            "unit_id": facts["unit_id"],
            "unit_folder": facts["unit_folder"],
            "chip_id": chip_id,
            "vendor": vendor,
            "inventory": {
                "stable_id": picked.get("stable_id"),
                "pci": picked.get("pci"),
                "arch": picked.get("arch"),
                "class": picked.get("class"),
                "family": facts["family"],
            },
            "settings_id": None,
            "note": "Unit folder created by chip init. Measurement records land here.",
        })
        created.append(f"records/{facts['unit_folder']}/")
        unit_created = True
    coverage = coverage_for_chip(chip_id, root=root) if existed else None
    result = {
        "existed": existed,
        "created_chip_folder": not existed,
        "created_unit_folder": unit_created,
        "vendor": vendor,
        "chip_id": chip_id,
        "family": facts["family"],
        "unit_id": facts["unit_id"],
        "unit_folder": facts["unit_folder"],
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
