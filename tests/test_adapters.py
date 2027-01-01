"""Vendor adapter interface tests. CPU-only; GPU paths use fixtures or walls."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adapters import (  # noqa: E402
    INTERFACE_METHODS,
    detect_all,
    live_adapters,
    load_adapters,
)
from adapters.base import STATUSES  # noqa: E402
from adapters.cpu import CpuAdapter  # noqa: E402
from adapters.cuda import CudaAdapter  # noqa: E402
from adapters.fake import adapters_from_fixture, default_fixture_path  # noqa: E402
from adapters.intel import IntelAdapter  # noqa: E402
from adapters.rocm import (  # noqa: E402
    GFX1010_RELEASE,
    gfx1010_library_status,
    parse_rocminfo_agents,
)
from adapters.vulkan import parse_vulkaninfo_summary  # noqa: E402
import anychip_cli  # noqa: E402
import capability_table  # noqa: E402

FIXTURE = default_fixture_path()


def _assert_record(rec):
    assert rec["status"] in STATUSES
    assert rec["status"] != "BLOCKED"
    assert "BLOCKED" not in json.dumps(rec)
    assert "boundary" in rec
    assert "date" in rec["boundary"]
    assert rec["boundary"].get("adapter")


def test_fixture_lists_owner_roster_devices():
    report = detect_all(fixtures=FIXTURE)
    names = [d.get("name") for d in report["devices"]]
    arches = [d.get("arch") for d in report["devices"]]
    assert "AMD Radeon RX 9070 XT" in names
    assert "AMD Radeon RX 5700 XT" in names
    assert "AMD Ryzen 9 9900X3D" in names
    assert "gfx1201" in arches
    assert "gfx1010" in arches
    adapters = {d["adapter"] for d in report["devices"]}
    assert "rocm" in adapters and "cpu" in adapters and "vulkan" in adapters


def test_fake_adapters_cover_the_interface():
    adapters = adapters_from_fixture(FIXTURE)
    assert adapters
    for adapter in adapters:
        listing = adapter.enumerate_devices()
        _assert_record(listing)
        for method in INTERFACE_METHODS:
            assert callable(getattr(adapter, method))
        for dev in listing.get("devices") or []:
            ident = adapter.read_identity(dev["id"])
            sensors = adapter.read_sensors(dev["id"])
            probe = adapter.compile_and_run_probe(dev["id"])
            isa = adapter.list_isa(dev["id"])
            for rec in (ident, sensors, probe, isa):
                _assert_record(rec)
            assert ident["status"] == "ok"
            assert ident["identity"]["arch"] == dev["arch"]
            # Fixture omits sensors and probe runs on purpose.
            assert sensors["status"] == "wall"
            assert probe["status"] == "wall"
            assert isa["status"] == "ok"


def test_intel_stub_is_wall_not_error():
    adapter = IntelAdapter()
    listing = adapter.enumerate_devices()
    _assert_record(listing)
    assert listing["devices"] == []
    assert listing["walls"]
    assert listing["walls"][0]["status"] == "wall"
    for method, args in (
        ("read_identity", ("none",)),
        ("read_sensors", ("none",)),
        ("compile_and_run_probe", ("none",)),
        ("list_isa", ("none",)),
    ):
        rec = getattr(adapter, method)(*args)
        _assert_record(rec)
        assert rec["status"] == "wall"
        assert "not implemented" in rec["reason"]


def test_cuda_adapter_missing_smi_is_wall_not_error():
    adapter = CudaAdapter()
    listing = adapter.enumerate_devices()
    _assert_record(listing)
    if not listing.get("devices"):
        assert listing.get("walls")
        assert listing["walls"][0]["status"] == "wall"
    for method, args in (
        ("read_identity", ("none",)),
        ("read_sensors", ("none",)),
        ("compile_and_run_probe", ("none",)),
        ("list_isa", ("none",)),
    ):
        rec = getattr(adapter, method)(*args)
        _assert_record(rec)
        if rec["status"] == "wall":
            assert rec["status"] != "BLOCKED"


def test_live_cpu_adapter_enumerates_this_host():
    adapter = CpuAdapter()
    listing = adapter.enumerate_devices()
    _assert_record(listing)
    assert listing["devices"]
    dev = listing["devices"][0]
    assert dev["kind"] == "cpu"
    ident = adapter.read_identity(dev["id"])
    _assert_record(ident)
    assert ident["status"] == "ok"
    isa = adapter.list_isa(dev["id"])
    _assert_record(isa)
    sensors = adapter.read_sensors(dev["id"])
    _assert_record(sensors)
    probe = adapter.compile_and_run_probe(dev["id"])
    _assert_record(probe)
    # gcc is present on CI; a wall is still a valid recorded result.
    assert probe["status"] in STATUSES


def test_live_detect_does_not_crash_without_gpu():
    report = detect_all()
    assert report["adapters"]
    names = [a["adapter"] for a in report["adapters"]]
    assert names == [
        "rocm", "vulkan", "cpu", "cuda", "intel",
        "amdxdna", "intel_vpu", "apple_ane", "metal",
    ]
    dumped = json.dumps(report)
    assert "BLOCKED" not in dumped
    cpu = [d for d in report["devices"] if d.get("adapter") == "cpu"]
    assert cpu, "CPU adapter must list the host CPU"


def test_live_rocm_and_vulkan_missing_tools_are_walls():
    adapters = {a.name: a for a in live_adapters(("rocm", "vulkan"))}
    for name, adapter in adapters.items():
        listing = adapter.enumerate_devices()
        _assert_record(listing)
        if not listing.get("devices"):
            assert listing.get("walls"), f"{name} missing devices must record a wall"


def test_parsers_read_sample_tool_output():
    rocminfo = """
*******
Agent 1
*******
  Name:                    AMD Ryzen 9 9900X3D
*******
Agent 2
*******
  Name:                    gfx1201
  Marketing Name:          AMD Radeon RX 9070 XT
  Uuid:                    GPU-TEST-1201
  Compute Unit:            64
*******
Agent 3
*******
  Name:                    gfx1010
  Marketing Name:          AMD Radeon RX 5700 XT
  Uuid:                    GPU-TEST-1010
  Compute Unit:            40
"""
    agents = parse_rocminfo_agents(rocminfo)
    assert [a["arch"] for a in agents] == ["gfx1201", "gfx1010"]
    assert agents[0]["cus"] == 64
    assert agents[1]["name"] == "AMD Radeon RX 5700 XT"

    vulkaninfo = """
GPU0:
	apiVersion         = 1.4.318
	driverVersion      = 25.2.8
	vendorID           = 0x1002
	deviceID           = 0x7550
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = AMD Radeon RX 9070 XT (RADV GFX1201)
GPU1:
	apiVersion         = 1.4.318
	driverVersion      = 25.2.8
	vendorID           = 0x1002
	deviceID           = 0x731f
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = AMD Radeon RX 5700 XT (RADV NAVI10)
"""
    devices = parse_vulkaninfo_summary(vulkaninfo)
    assert len(devices) == 2
    assert devices[0]["vendor"] == "amd"
    assert "9070" in devices[0]["name"]
    assert devices[0]["arch"] == "gfx1201"


def test_cli_detect_fixtures_text_and_json(capsys):
    rc = anychip_cli.main(["detect", "--fixtures", FIXTURE])
    assert rc == 0
    out = capsys.readouterr().out
    assert "RX 9070 XT" in out
    assert "RX 5700 XT" in out
    assert "9900X3D" in out
    assert "gfx1201" in out
    assert "gfx1010" in out
    assert "wall:" in out
    assert "BLOCKED" not in out

    rc = anychip_cli.main(["detect", "--fixtures", FIXTURE, "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    names = [d.get("name") for d in report["devices"]]
    assert "AMD Radeon RX 9070 XT" in names
    assert "AMD Ryzen 9 9900X3D" in names


def test_cli_module_invocation():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "detect",
         "--fixtures", FIXTURE],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "gfx1201" in proc.stdout
    assert "9900X3D" in proc.stdout


def test_profiles_carry_vendor_and_adapter_and_still_load():
    registry = capability_table.dtype_registry.load_registry()
    expected = {
        "chips/amd/gfx1201/profile.json": ("amd", "rocm"),
        "chips/amd/gfx1010/profile.json": ("amd", "rocm"),
        "chips/amd/gfx1036/profile.json": ("amd", "rocm"),
        "chips/amd/cpu-package-0/profile.json": ("amd", "cpu"),
        "chips/amd/cpu-igpu-9900/profile.json": ("amd", "cpu"),
    }
    for name, (vendor, adapter) in expected.items():
        path = ROOT / name
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert raw["vendor"] == vendor
        assert raw["adapter"] == adapter
        loaded = capability_table.load_profile(str(path), registry)
        assert loaded["device"] == raw["device"]
        assert loaded["vendor"] == vendor
        assert loaded["adapter"] == adapter


def test_old_profile_without_vendor_still_loads(tmp_path):
    prof = {
        "device": "legacy",
        "kind": "gpu",
        "source": "compat fixture",
        "cells": {
            "fp16": {"status": "native", "evidence": "compat"},
        },
    }
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(prof), encoding="utf-8")
    loaded = capability_table.load_profile(str(path))
    assert loaded["device"] == "legacy"
    assert loaded.get("vendor") is None
    assert loaded.get("adapter") is None


def test_load_adapters_fixture_env(monkeypatch):
    monkeypatch.setenv("ANYCHIP_ADAPTER_FIXTURES", FIXTURE)
    adapters = load_adapters()
    assert [a.name for a in adapters] == [
        "rocm", "vulkan", "cpu", "cuda", "intel"]


def test_gfx1010_missing_library_path_points_at_pinned_release(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ANYCHIP_HIPBLASLT_GFX1010_INSTALL", raising=False)
    status = gfx1010_library_status()
    assert status["missing"] == ["hipblaslt", "rocblas"]
    hip = status["libraries"]["hipblaslt"]["published"]
    roc = status["libraries"]["rocblas"]["published"]
    assert hip["name"] == "hipblaslt-gfx1010-install.tar.gz"
    assert hip["bytes"] == 73644809
    assert hip["sha256"] == (
        "648812a8c8fc412f7e817dd3421a7fc63348e569c3156ad88a413aa5b037e9fd")
    assert roc["name"] == "rocblas-gfx1010-install.tar.gz"
    assert roc["bytes"] == 12829579
    assert roc["sha256"] == (
        "98d120891f0c0b82bf8f0f9b91d6c23e7a8e4ec0d9bf15fbf8b2dcb57f0db1f9")
    assert status["release"]["tag"] == "gfx1010-installs-rocm7.2.4"
    assert status["release"]["url"] == GFX1010_RELEASE["url"]
    assert "gfx1010-installs-rocm7.2.4" in hip["url"]
    # Adapter reports the pins; it does not fetch the tarballs.
    assert not (tmp_path / "hipblaslt-gfx1010-install.tar.gz").exists()
    assert not (tmp_path / "rocblas-gfx1010-install.tar.gz").exists()


def test_gfx1010_present_library_path_does_not_need_release(monkeypatch, tmp_path):
    hip = tmp_path / "hipblaslt-gfx1010-install"
    roc = tmp_path / "rocblas-gfx1010-install"
    (hip / "lib").mkdir(parents=True)
    (roc / "lib").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANYCHIP_HIPBLASLT_GFX1010_INSTALL", str(hip))
    status = gfx1010_library_status()
    assert status["missing"] == []
    assert status["libraries"]["hipblaslt"]["present"] is True
    assert status["libraries"]["rocblas"]["present"] is True
    assert "published" not in status["libraries"]["hipblaslt"]
