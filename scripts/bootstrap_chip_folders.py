#!/usr/bin/env python3
"""One-shot scaffold for migrated owner chip folders. Does not change profile values."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chip_layout.findings import split_ledger  # noqa: E402
from chip_layout.settings import owner_settings_block, render_template  # noqa: E402

CHIPS = {
    ("amd", "gfx1201"): {
        "legacy": "profiles/gfx1201.json",
        "unit_id": "pci:0000:03:00.0:1002:744c",
        "unit_folder": "pci_0000_03_00.0_1002_744c",
        "readme": {
            "name": "AMD Radeon RX 9070 XT",
            "arch": "gfx1201",
            "pci": "0000:03:00.0",
            "pci_id": "1002:744c",
            "how": "gfx target gfx1201 from ROCm/rocminfo; PCI 1002:744c from ids/known-devices.json; inventory unit pci:0000:03:00.0",
        },
    },
    ("amd", "gfx1010"): {
        "legacy": "profiles/gfx1010.json",
        "unit_id": "pci:0000:04:00.0:1002:731f",
        "unit_folder": "pci_0000_04_00.0_1002_731f",
        "readme": {
            "name": "AMD Radeon RX 5700 XT",
            "arch": "gfx1010",
            "pci": "0000:04:00.0",
            "pci_id": "1002:731f",
            "how": "gfx target gfx1010 from ROCm/rocminfo; PCI 1002:731f from ids/known-devices.json; inventory unit pci:0000:04:00.0",
        },
    },
    ("amd", "gfx1036"): {
        "legacy": "profiles/gfx1036.json",
        "unit_id": "pci:0000:0c:00.0",
        "unit_folder": "pci_0000_0c_00.0",
        "readme": {
            "name": "AMD Radeon Graphics (9900X3D iGPU)",
            "arch": "gfx1036",
            "pci": "0000:0c:00.0",
            "pci_id": "unknown in committed known-devices.json",
            "how": "gfx target gfx1036 from the in-repo iGPU profile; inventory PCI 0000:0c:00.0; chip-id is the gfx target, not the marketing name",
        },
    },
    ("amd", "cpu-package-0"): {
        "legacy": "profiles/cpu.json",
        "unit_id": "cpu:package:0",
        "unit_folder": "cpu_package_0",
        "readme": {
            "name": "AMD Ryzen 9 9900X3D",
            "arch": "x86_64",
            "pci": None,
            "pci_id": None,
            "how": "inventory stable id cpu:package:0; chip-id cpu-package-0 is the inventory hardware id, not the marketing name 9900X3D",
        },
    },
    ("amd", "cpu-igpu-9900"): {
        "legacy": "profiles/cpu+igpu9900.json",
        "unit_id": "cpu:package:0+pci:0000:0c:00.0",
        "unit_folder": "cpu_package_0_pci_0000_0c_00.0",
        "readme": {
            "name": "CPU+iGPU combo (pair profile)",
            "arch": "cpu+igpu9900",
            "pci": "0000:0c:00.0",
            "pci_id": None,
            "how": "combo profile measured as its own device; not a substitute for the CPU or iGPU folders",
        },
    },
}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def readme_text(vendor, chip_id, meta):
    info = meta["readme"]
    return "\n".join([
        f"# {vendor}/{chip_id}",
        "",
        "Identity for this chip folder. chip-id is a hardware ID, never a marketing name.",
        "",
        f"- Vendor: `{vendor}`",
        f"- chip-id: `{chip_id}`",
        f"- Adapter name (not the chip-id): `{info['name']}`",
        f"- Arch: `{info['arch']}`",
        f"- PCI: `{info['pci']}`",
        f"- PCI vendor:device: `{info['pci_id']}`",
        f"- Owner unit id: `{meta['unit_id']}`",
        f"- Legacy profile path: `{meta['legacy']}`",
        "",
        "## How identified",
        "",
        info["how"],
        "",
        "Provenance: committed profiles, `upstream.lock.json`, `ids/known-devices.json`,",
        "and inventory PCI addresses from the owner-rig fixture.",
        "",
    ])


def settings_text(vendor, chip_id):
    text = render_template(vendor, chip_id)
    return text.replace(
        "## Recorded settings\n\n_None yet._\n",
        "## Recorded settings\n\n" + owner_settings_block() + "\n",
    )


def main():
    split_ledger(ROOT)
    for (vendor, chip_id), meta in CHIPS.items():
        folder = ROOT / "chips" / vendor / chip_id
        profile_path = folder / "profile.json"
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        (folder / "README.md").write_text(readme_text(vendor, chip_id, meta), encoding="utf-8")
        (folder / "SETTINGS-AND-SUGGESTIONS.md").write_text(
            settings_text(vendor, chip_id), encoding="utf-8")
        unit = folder / "records" / meta["unit_folder"]
        unit.mkdir(parents=True, exist_ok=True)
        write_json(unit / "unit.json", {
            "unit_id": meta["unit_id"],
            "unit_folder": meta["unit_folder"],
            "chip_id": chip_id,
            "vendor": vendor,
            "settings_id": "owner-rig-rocm-7.2.4",
            "legacy_profile": meta["legacy"],
        })
        write_json(unit / "measurements.json", {
            "id": f"{chip_id}-owner-profile-migration",
            "legacy": True,
            "migrated": True,
            "chip_id": chip_id,
            "unit_id": meta["unit_id"],
            "settings_id": "owner-rig-rocm-7.2.4",
            "source_commit": "migrated from " + meta["legacy"],
            "note": "Migrated owner measurement store. Values live in profile.json and are unchanged.",
            "profile_device": profile.get("device"),
            "n_cells": len(profile.get("cells") or {}),
        })
    print("scaffolded chip folders")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
