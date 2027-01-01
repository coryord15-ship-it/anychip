#!/usr/bin/env python3
"""Generate labelled FIXTURE DATA signed submissions. Not measurements."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "scripts"))

from trust.bundle import build_bundle  # noqa: E402
from trust.sign import generate_keypair, sign_bundle, write_keypair  # noqa: E402

FIXTURE_ENV = {
    "device_identity": {
        "device": "fixture",
        "sku_id": None,
        "name": "FIXTURE DEVICE",
        "arch": None,
        "vendor": None,
        "kind": None,
        "serial_hash": None,
    },
    "driver": "fixture-driver",
    "rocm": "0.0.0-fixture",
    "clang": None,
    "os": {
        "system": "FixtureOS",
        "release": "0",
        "machine": "fixture",
        "lock_os": None,
        "lock_kernel": None,
    },
    "stack_pin": {
        "lock_file": "upstream.lock.json",
        "lock_sha256": None,
        "schema_version": 1,
        "rocm": "0.0.0-fixture",
        "driver": "fixture-driver",
        "generated": None,
    },
    "tool": {
        "name": "anychip",
        "version": "0.1.0",
        "commit": "fixture",
    },
}


def sample(sample_id, sku_id, serial_hex, throughput):
    return {
        "schema": 1,
        "sample_id": sample_id,
        "serial_hash": "sha256:" + serial_hex,
        "sku_id": sku_id,
        "board_vendor": "FIXTURE-VENDOR",
        "bios_version": "FIXTURE-VBIOS",
        "stack_pin": {"rocm": "0.0.0-fixture", "driver": "fixture-driver"},
        "origin": "community",
        "measurements": {
            "clock_mhz": 2000,
            "throughput": {
                "value": throughput,
                "unit": "TFLOPS",
                "kind": "library_gemm",
            },
        },
        "fixture": True,
        "label": "FIXTURE DATA - not a real measurement",
    }


def record(sku_id, feature, status, measured=None, unit="TFLOPS"):
    rec = {
        "id": f"fixture-{sku_id}:{feature}",
        "sku_id": sku_id,
        "feature": feature,
        "status": status,
        "measured": measured,
        "unit": unit if measured is not None else None,
        "kind": "library_gemm" if status == "NATIVE" else None,
        "boundary": {
            "device": sku_id,
            "driver": "fixture-driver",
            "rocm": "0.0.0-fixture",
            "date": "2027-01-01",
        },
        "evidence": f"submissions/fixtures/{sku_id}-a.json",
    }
    if status == "EMULATED":
        rec["emulation"] = {
            "fixpack": "DRAFT - NOT POSTED",
            "path": "https://github.com/coryord15-ship-it/anychip/tree/main/fixpacks",
        }
        rec["kind"] = "emulated_gemm"
    if status == "WALL":
        rec["wall_reason"] = "fixture wall: no baseline yet"
        rec["measured"] = None
    return rec


def main():
    key_path = ROOT / "FIXTURE-KEY.json"
    if key_path.is_file():
        keypair = json.loads(key_path.read_text(encoding="utf-8"))
    else:
        keypair = generate_keypair()
        write_keypair(key_path, keypair)
        note = json.loads(key_path.read_text(encoding="utf-8"))
        note["label"] = "FIXTURE KEY - not a real submitter key"
        note["fixture"] = True
        key_path.write_text(json.dumps(note, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")

    bundles = []

    env_9070 = dict(FIXTURE_ENV)
    env_9070["device_identity"] = dict(FIXTURE_ENV["device_identity"])
    env_9070["device_identity"]["sku_id"] = "rx-9070-xt"
    env_9070["device_identity"]["kind"] = "gpu"
    env_9070["device_identity"]["vendor"] = "AMD"
    b1 = build_bundle(
        records=[
            record("rx-9070-xt", "fp16", "NATIVE", 10.0),
            record("rx-9070-xt", "bf16", "NATIVE", 10.5),
            record("rx-9070-xt", "int4", "EMULATED", 4.0),
            record("rx-9070-xt", "fp8_e4m3", "NATIVE", 12.0),
        ],
        samples=[sample("fixture-9070-a", "rx-9070-xt", "a" * 64, 10.0)],
        environment=env_9070,
        fixture=True,
        label="FIXTURE DATA - not a real measurement",
        bundle_id="fixture-rx-9070-xt-a",
        device="gfx1201",
    )
    bundles.append(("rx-9070-xt-a.json", sign_bundle(b1, keypair)))

    env_9070b = dict(env_9070)
    b2 = build_bundle(
        records=[
            record("rx-9070-xt", "fp16", "NATIVE", 10.2),
        ],
        samples=[sample("fixture-9070-b", "rx-9070-xt", "b" * 64, 10.2)],
        environment=env_9070b,
        fixture=True,
        label="FIXTURE DATA - not a real measurement",
        bundle_id="fixture-rx-9070-xt-b",
        device="gfx1201",
    )
    bundles.append(("rx-9070-xt-b.json", sign_bundle(b2, keypair)))

    # Outlier vs the other rx-9070-xt fixture samples. Human review only.
    b3 = build_bundle(
        records=[
            record("rx-9070-xt", "fp16", "NATIVE", 40.0),
        ],
        samples=[sample("fixture-9070-outlier", "rx-9070-xt", "c" * 64, 40.0)],
        environment=env_9070b,
        fixture=True,
        label="FIXTURE DATA - not a real measurement",
        bundle_id="fixture-rx-9070-xt-outlier",
        device="gfx1201",
    )
    bundles.append(("rx-9070-xt-outlier.json", sign_bundle(b3, keypair)))

    env_5700 = dict(FIXTURE_ENV)
    env_5700["device_identity"] = dict(FIXTURE_ENV["device_identity"])
    env_5700["device_identity"]["sku_id"] = "rx-5700-xt"
    env_5700["device_identity"]["kind"] = "gpu"
    env_5700["device_identity"]["vendor"] = "AMD"
    b4 = build_bundle(
        records=[
            record("rx-5700-xt", "fp16", "EMULATED", 2.0),
            record("rx-5700-xt", "fp64", "NATIVE", 0.5),
            record("rx-5700-xt", "bf16", "WALL"),
        ],
        samples=[sample("fixture-5700-a", "rx-5700-xt", "d" * 64, 2.0)],
        environment=env_5700,
        fixture=True,
        label="FIXTURE DATA - not a real measurement",
        bundle_id="fixture-rx-5700-xt-a",
        device="gfx1010",
    )
    bundles.append(("rx-5700-xt-a.json", sign_bundle(b4, keypair)))

    env_cpu = dict(FIXTURE_ENV)
    env_cpu["device_identity"] = dict(FIXTURE_ENV["device_identity"])
    env_cpu["device_identity"]["sku_id"] = "ryzen-9-9900x3d"
    env_cpu["device_identity"]["kind"] = "cpu"
    env_cpu["device_identity"]["vendor"] = "AMD"
    b5 = build_bundle(
        records=[
            record("ryzen-9-9900x3d", "fp32", "NATIVE", 1.5),
            record("ryzen-9-9900x3d", "fp16", "EMULATED", 0.1),
        ],
        samples=[sample("fixture-cpu-a", "ryzen-9-9900x3d", "e" * 64, 1.5)],
        environment=env_cpu,
        fixture=True,
        label="FIXTURE DATA - not a real measurement",
        bundle_id="fixture-ryzen-9-9900x3d-a",
        device="9900x3d",
    )
    bundles.append(("ryzen-9-9900x3d-a.json", sign_bundle(b5, keypair)))

    env_apple = dict(FIXTURE_ENV)
    env_apple["device_identity"] = dict(FIXTURE_ENV["device_identity"])
    env_apple["device_identity"]["sku_id"] = "apple-silicon-metal"
    env_apple["device_identity"]["kind"] = "soc"
    env_apple["device_identity"]["vendor"] = "Apple"
    b6 = build_bundle(
        records=[
            record("apple-silicon-metal", "fp16", "WALL"),
        ],
        samples=[],
        environment=env_apple,
        fixture=True,
        label="FIXTURE DATA - not a real measurement",
        bundle_id="fixture-apple-silicon-metal-wall",
        device="apple-silicon-metal",
    )
    bundles.append(("apple-silicon-metal-wall.json", sign_bundle(b6, keypair)))

    out_dir = ROOT / "submissions" / "fixtures"
    for name, bundle in bundles:
        path = out_dir / name
        path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
