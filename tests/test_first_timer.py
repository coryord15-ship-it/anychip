"""First-timer quickstart: device selection and --version. CPU-only."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import anychip_cli
from chip_layout.scaffold import pick_device
from driver.metadata import anychip_version

ROOT = Path(__file__).resolve().parent.parent
INV = ROOT / "tests" / "fixtures" / "inventory" / "owner-rig.json"


def test_multi_device_init_lists_ids_and_does_not_pick():
    proc = subprocess.run(
        [sys.executable, "-m", "anychip_cli", "chip", "init",
         "--fixtures", str(INV), "--dry-run"],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert proc.returncode == 2
    err = proc.stderr
    assert "several devices found" in err
    assert "pass --device" in err
    assert "detected:" in err
    assert "gpu0" in err or "gfx1201" in err
    assert "aliases=" in err


def test_pick_device_error_lists_stable_ids():
    inventory = {
        "devices": [
            {"stable_id": "pci-a", "aliases": ["gpu0", "gfx1201"],
             "status": "available", "class": "dgpu"},
            {"stable_id": "pci-b", "aliases": ["gpu1", "gfx1010"],
             "status": "available", "class": "dgpu"},
        ]
    }
    try:
        pick_device(inventory)
    except ValueError as exc:
        text = str(exc)
    else:
        raise AssertionError("expected multi-device refusal")
    assert "pci-a" in text and "pci-b" in text
    assert "gpu0" in text and "gpu1" in text


def test_explicit_device_still_selects():
    inventory = {
        "devices": [
            {"stable_id": "pci-a", "aliases": ["gpu0"],
             "status": "available", "class": "dgpu"},
            {"stable_id": "pci-b", "aliases": ["gpu1"],
             "status": "available", "class": "dgpu"},
        ]
    }
    picked = pick_device(inventory, device="gpu1")
    assert picked["stable_id"] == "pci-b"


def test_version_flag_prints_installed_package_version(capsys):
    rc = anychip_cli.main(["--version"])
    assert rc == 0
    assert capsys.readouterr().out.strip() == anychip_version()

    rc = anychip_cli.main(["--version", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"version": anychip_version()}


def test_quickstart_docs_show_device_flag():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    learning = (ROOT / "LEARNING.md").read_text(encoding="utf-8")
    assert "anychip chip init --device" in readme
    assert "anychip chip init --device" in learning
    assert "anychip inventory" in readme
