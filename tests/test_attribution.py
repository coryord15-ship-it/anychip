"""Device attribution cross-check tests. Fixture trees only.

The iGPU+dGPU fixture models the session bug: a sampler that reads
card3 (iGPU, flat 2200 MHz) must not stamp the RX 9070 XT
(card1, PCI 0000:03:00.0).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trust.attribution import (  # noqa: E402
    MISMATCH,
    build_inventory,
    check_attribution,
    inventory_from_fixture,
    stamp_allowed,
)
from trust.bundle import export_bundle  # noqa: E402
from trust.keys import generate_keypair, write_keypair  # noqa: E402
from unit_variation.census import census_gpu  # noqa: E402
from unit_variation.live_run import read_gpu_sensors  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "attribution"
IGPU = FIX / "igpu-dgpu"
TWO = FIX / "two-dgpu"


def _inv(tree):
    payload = json.loads((tree / "inventory.json").read_text(encoding="utf-8"))
    assert payload["fixture"] is True
    assert "FIXTURE DATA" in payload["label"]
    return inventory_from_fixture(payload)


def test_fixture_readme_labelled():
    text = (FIX / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in text


def test_matching_dgpu_attribution_ok():
    inv = _inv(IGPU)
    claim = {
        "drm_card": "card1",
        "pci": "0000:03:00.0",
        "hwmon": "hwmon2",
        "hip_index": 0,
    }
    verdict = check_attribution(claim, inv)
    assert verdict["ok"] is True
    assert verdict["device"]["pci"] == "0000:03:00.0"
    sensors = read_gpu_sensors(
        drm_root=IGPU / "drm",
        hwmon_root=IGPU / "hwmon",
        attribution=claim,
        inventory=inv,
    )
    assert sensors["clock_mhz"] == 2516.0
    assert sensors["stamped"] is True
    assert "BLOCKED" not in json.dumps(sensors)


def test_igpu_sampler_mismatch_refuses_stamp():
    inv = _inv(IGPU)
    # Sampler path is the iGPU; claim names the 9070 XT.
    claim = {
        "drm_card": "card1",
        "pci": "0000:03:00.0",
        "hwmon": "hwmon4",
        "hip_index": 0,
    }
    verdict = check_attribution(claim, inv)
    assert verdict["ok"] is False
    assert verdict["reason"] == MISMATCH
    ok, wall = stamp_allowed(claim, inv)
    assert ok is False
    assert wall["reason"] == MISMATCH
    sensors = read_gpu_sensors(
        drm_root=IGPU / "drm",
        hwmon_root=IGPU / "hwmon",
        attribution=claim,
        inventory=inv,
    )
    assert sensors["clock_mhz"] is None
    assert sensors["stamped"] is False
    assert any(w.get("reason") == MISMATCH for w in sensors["walls"])
    # The iGPU clock 2200 must not be stamped onto the dGPU record.
    assert sensors["clock_mhz"] != 2200
    census = census_gpu(
        device="gfx1201",
        drm_root=str(IGPU / "drm"),
        hwmon_root=str(IGPU / "hwmon"),
        attribution=claim,
        live=False,
    )
    assert census["status"] == "wall"
    assert census["wall_reason"] == MISMATCH


def test_two_dgpu_wrong_card_refuses_stamp():
    inv = _inv(TWO)
    claim = {
        "drm_card": "card1",
        "pci": "0000:03:00.0",
        "hwmon": "hwmon3",
        "hip_index": 0,
    }
    verdict = check_attribution(claim, inv)
    assert verdict["ok"] is False
    assert verdict["reason"] == MISMATCH
    sensors = read_gpu_sensors(
        drm_root=TWO / "drm",
        hwmon_root=TWO / "hwmon",
        attribution=claim,
        inventory=inv,
    )
    assert sensors["stamped"] is False
    assert sensors["clock_mhz"] is None
    # No claim on a two-dGPU host also refuses to guess.
    guessed = read_gpu_sensors(
        drm_root=TWO / "drm",
        hwmon_root=TWO / "hwmon",
        inventory=inv,
    )
    assert guessed["stamped"] is False
    assert guessed["clock_mhz"] is None


def test_sign_refuses_attribution_mismatch(tmp_path):
    inv = _inv(IGPU)
    key = tmp_path / "ed25519.json"
    write_keypair(key, generate_keypair())
    records = [{
        "id": "fp16_wmma_kernel",
        "kind": "kernel_microbench",
        "measured": 1.0,
        "unit": "TFLOPS",
        "attribution": {
            "drm_card": "card1",
            "pci": "0000:03:00.0",
            "hwmon": "hwmon4",
            "hip_index": 0,
        },
        "fixture": True,
        "label": "FIXTURE DATA - not a real measurement",
    }]
    raised = False
    try:
        export_bundle(
            records=records,
            samples=[],
            device="gfx1201",
            sku_id="rx-9070-xt",
            sclk_stamp=2516,
            sign=True,
            key_path=key,
            fixture=True,
            label="FIXTURE DATA - not a real measurement",
            root=ROOT,
            inventory=inv,
        )
    except ValueError as exc:
        raised = True
        assert "attribution mismatch" in str(exc)
    assert raised


def test_sysfs_inventory_reads_fixture_pci():
    inv = build_inventory(
        drm_root=str(IGPU / "drm"),
        hwmon_root=str(IGPU / "hwmon"),
        hip_devices=[
            {"index": 0, "pci": "0000:03:00.0"},
            {"index": 1, "pci": "0000:0c:00.0"},
        ],
    )
    by_card = inv["by_drm"]
    assert by_card["card1"]["pci"] == "0000:03:00.0"
    assert by_card["card3"]["pci"] == "0000:0c:00.0"
    assert by_card["card1"]["hwmon"] == "hwmon2"
    assert by_card["card3"]["hwmon"] == "hwmon4"
