"""Allowlisted ID resolver. Offline FIXTURE snapshots only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anychip_cli  # noqa: E402
from ids.collectors import collect  # noqa: E402
from ids.resolve import propose_table, resolve_query  # noqa: E402
from ids.sources import load_allowlist  # noqa: E402
from inventory.collect import collect_inventory  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "ids"
UNKNOWN = ROOT / "tests" / "fixtures" / "inventory" / "unknown-gpu.json"
UNKNOWN_IGPU = ROOT / "tests" / "fixtures" / "inventory" / "unknown-igpu.json"
OWNER = ROOT / "tests" / "fixtures" / "inventory" / "owner-rig.json"


def test_allowlist_config_present():
    allow = load_allowlist()
    assert allow["never_auto_push"] is True
    assert "pci.ids" in allow["sources"]
    assert "apple_silicon" in allow["platforms"]
    assert "riscv" in allow["platforms"]
    readme = (FIX / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in readme


def test_offline_pci_lookup_looked_up_not_driver_reported():
    result = resolve_query(
        "pci_id=1002:13ff", fixtures=str(FIX), offline=True)
    assert result["n_hits"] >= 1
    assert result["provenance"] == "looked-up"
    for hit in result["hits"]:
        assert hit["provenance"] == "looked-up"
        assert hit["provenance"] != "driver-reported"
        assert hit["source_url"]
        assert hit["retrieval_date"]
        assert hit["matched_text"]
    assert "BLOCKED" not in json.dumps(result)


def test_hardware_facts_win_on_conflict():
    result = resolve_query(
        "pci_id=1002:744c", fixtures=str(FIX), offline=True,
        hardware_facts={"name": "driver-name-gfx1201", "arch": "gfx1201"})
    assert result["name_provenance"] == "driver-reported"
    assert result["resolved_name"] == "driver-name-gfx1201"
    if result.get("conflict"):
        assert result["conflict"]["winner"] == "hardware"


def test_platform_key_amd_gfx():
    result = resolve_query(
        "gfx_target=gfx13xx", platform="amd_gpu",
        fixtures=str(FIX), offline=True)
    assert result["n_hits"] >= 1
    assert result["provenance"] == "looked-up"


def test_platform_key_cpuid():
    result = resolve_query(
        "cpuid_family_model=26:8", platform="amd_cpu",
        fixtures=str(FIX), offline=True)
    assert result["platform"] == "amd_cpu"
    assert result["n_hits"] >= 1


def test_platform_key_nvidia():
    result = resolve_query(
        "pci_id=10de:2684", fixtures=str(FIX), offline=True)
    assert result["platform"] == "nvidia"
    assert result["n_hits"] >= 1
    assert any("cuda" in (h["source_id"] + h["matched_text"]).lower()
               or h["source_id"] in ("nvidia_cuda_cc", "pci.ids",
                                     "linux_nouveau", "vulkan_gpuinfo")
               for h in result["hits"])


def test_platform_key_intel():
    result = resolve_query(
        "pci_id=8086:56a0", fixtures=str(FIX), offline=True)
    assert result["platform"] == "intel_gpu_npu"
    assert result["n_hits"] >= 1


def test_platform_key_apple():
    result = resolve_query(
        "hw_model=Mac15,9", platform="apple_silicon",
        fixtures=str(FIX), offline=True)
    assert result["n_hits"] >= 1
    metal = resolve_query(
        "metal_gpu_family=apple9", platform="apple_silicon",
        fixtures=str(FIX), offline=True)
    assert metal["n_hits"] >= 1


def test_platform_key_qualcomm():
    result = resolve_query(
        "dt_compatible=qcom,adreno-730",
        platform="qualcomm_adreno_hexagon",
        fixtures=str(FIX), offline=True)
    assert result["n_hits"] >= 1


def test_platform_key_mali():
    result = resolve_query(
        "dt_compatible=arm,mali-g710", platform="arm_mali",
        fixtures=str(FIX), offline=True)
    assert result["n_hits"] >= 1


def test_platform_key_riscv():
    result = resolve_query(
        "marchid=0x8000000000000007", platform="riscv",
        fixtures=str(FIX), offline=True)
    assert result["n_hits"] >= 1


def test_platform_key_android():
    result = resolve_query(
        "ro_soc_model=SM8550", platform="android",
        fixtures=str(FIX), offline=True)
    assert result["n_hits"] >= 1


def test_collectors_linux_windows_and_stubs():
    linux = collect("linux", fixtures=str(FIX / "collect-linux.json"))
    assert linux["stub"] is False
    assert linux["keys"]
    windows = collect("windows", fixtures=str(FIX / "collect-windows.json"))
    assert windows["stub"] is False
    apple = collect("apple", fixtures=str(FIX / "collect-apple.json"))
    assert apple["stub"] is False
    assert apple["keys"]
    android = collect("android", fixtures=str(FIX / "collect-android.json"))
    assert android["stub"] is True
    dt = collect("device-tree", fixtures=str(FIX / "collect-dt.json"))
    assert dt["stub"] is True


def test_unknown_gpu_inventory_stable_id_unknown_family():
    report = collect_inventory(fixtures=str(UNKNOWN))
    assert report["n_devices"] == 1
    dev = report["devices"][0]
    assert dev["stable_id"]
    assert "13ff" in dev["stable_id"]
    assert dev["class"] == "dgpu"
    assert dev["family"] == "unknown family"
    assert dev["arch"] == "gfx13xx"
    assert dev.get("counting_basis")
    assert "tops_v1" in dev["counting_basis"]
    # Not skipped, not renamed from a marketing guess.
    assert dev["status"] == "available"
    blob = json.dumps(report)
    assert "BLOCKED" not in blob


def test_unknown_igpu_classified_from_hardware_not_name():
    report = collect_inventory(fixtures=str(UNKNOWN_IGPU))
    dev = report["devices"][0]
    assert dev["class"] == "igpu"
    assert dev["family"] == "unknown family"
    assert "9070" in (dev.get("name") or "")
    assert dev["stable_id"]


def test_owner_rig_9070_topology_from_driver_not_name():
    report = collect_inventory(fixtures=str(OWNER))
    gpu = [d for d in report["devices"] if d.get("arch") == "gfx1201"][0]
    assert gpu["shader_engines"] == 4
    assert gpu["shader_arrays_per_engine"] == 2
    assert gpu["compute_units_per_shader_array"] == 8
    assert gpu["enabled_cus"] == 64
    assert gpu["topology"]["from_name"] is False
    assert gpu["topology_source"] == "driver"
    product = (gpu["shader_engines"] * gpu["shader_arrays_per_engine"]
               * gpu["compute_units_per_shader_array"])
    assert product == 64


def test_pending_driver_leaked_ids_have_no_performance():
    known = json.loads((ROOT / "ids" / "known-devices.json").read_text(
        encoding="utf-8"))
    pending = {row.get("gfx_target"): row for row in known["pending"]}
    assert pending["gfx1170"]["pci_id"] == "1002:1903"
    assert pending["gfx1170"]["cu_count_driver_leak"] == 8
    assert pending["gfx1171"]["pci_id"] == "1002:190b"
    assert pending["gfx1171"]["cu_count_driver_leak"] == 4
    assert pending["gfx1172"]["pci_id"] == "1002:190d"
    assert pending["gfx1172"]["cu_count_driver_leak"] == 2
    assert pending["gfx13xx"]["status"] == "seen in drivers, not verified"
    for row in known["pending"]:
        assert row["status"] == "seen in drivers, not verified"
        assert row["performance"] is None
        assert row["family"] == "unknown family"


def test_propose_table_never_auto_push(tmp_path):
    result = resolve_query(
        "pci_id=1002:13ff", fixtures=str(FIX), offline=True)
    proposed, added = propose_table([result])
    assert proposed["never_auto_push"] is True
    assert added
    out = tmp_path / "known-devices.proposed.json"
    rc = anychip_cli.main([
        "ids", "resolve", "--offline", "--fixtures", str(FIX),
        "--query", "pci_id=1002:13ff", "--propose-out", str(out), "--json",
    ])
    assert rc == 0
    assert out.is_file()
    blob = json.loads(out.read_text(encoding="utf-8"))
    assert blob["never_auto_push"] is True


def test_cli_resolve_offline(capsys):
    rc = anychip_cli.main([
        "ids", "resolve", "--offline", "--fixtures", str(FIX),
        "--query", "hw_model=Mac15,9", "--platform", "apple_silicon",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "looked-up" in out
    live = (ROOT / "ids" / "LIVE.md").read_text(encoding="utf-8")
    assert "anychip ids resolve" in live
    assert "auto-pushed" in live.lower()
