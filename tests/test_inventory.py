"""System inventory fixtures. All payloads are FIXTURE DATA."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inventory.classify import classify_device  # noqa: E402
from inventory.collect import collect_inventory, diff_inventories  # noqa: E402
from inventory.run import plan_runs  # noqa: E402
from inventory.select import resolve_selection  # noqa: E402
import anychip_cli  # noqa: E402
import battery_scheduler  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "inventory"
OWNER = FIX / "owner-rig.json"
OWNER_OFF = FIX / "owner-rig-igpu-disabled.json"
NPU = FIX / "npu-system.json"
SOC = FIX / "unified-soc.json"
PARTIAL = FIX / "headless-partial.json"
MERGE = FIX / "duplicate-merge.json"
NAME = FIX / "name-must-not-classify.json"


def _load(path):
    report = collect_inventory(fixtures=str(path))
    blob = json.dumps(report)
    assert "BLOCKED" not in blob
    assert report["fixture"] is True
    assert "FIXTURE DATA" in (report.get("label") or "")
    for dev in report["devices"]:
        assert dev.get("counting_basis")
        assert "sclk_stamp" in dev
        assert isinstance(dev.get("boundary"), dict)
        assert dev["status"] in (
            "available", "driver-missing", "disabled",
            "passthrough", "unsupported")
        assert dev["class"] in (
            "cpu", "igpu", "dgpu", "npu", "soc-unified", "other")
    return report


def test_fixture_readme_labelled():
    text = (FIX / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in text


def test_owner_rig_four_devices_igpu_vs_dgpu():
    report = _load(OWNER)
    by_class = {}
    for dev in report["devices"]:
        by_class.setdefault(dev["class"], []).append(dev)
    assert len(report["devices"]) == 4
    assert len(by_class["cpu"]) == 1
    assert len(by_class["igpu"]) == 1
    assert len(by_class["dgpu"]) == 2
    cpu = by_class["cpu"][0]
    igpu = by_class["igpu"][0]
    dgpcs = {d["arch"]: d for d in by_class["dgpu"]}
    assert "9900X3D" in (cpu.get("name") or "")
    assert cpu["stable_id"] == "cpu:package:0"
    assert igpu["arch"] == "gfx1036"
    assert igpu["pci"] == "0000:0c:00.0"
    assert igpu["memory"]["kind"] == "shared"
    assert "gfx1201" in dgpcs and "gfx1010" in dgpcs
    assert dgpcs["gfx1201"]["pci"] == "0000:03:00.0"
    assert dgpcs["gfx1201"]["hip_index"] == 0
    assert dgpcs["gfx1201"]["drm_card"] == "card1"
    assert dgpcs["gfx1201"]["hwmon"] == "hwmon2"
    assert set(dgpcs["gfx1201"]["adapters"]) >= {"rocm", "vulkan", "sysfs"}
    aliases = {a for d in report["devices"] for a in d.get("aliases") or []}
    assert "igpu" in aliases and "cpu" in aliases
    assert "gpu0" in aliases
    # Attribution reused: matching claim is ok.
    assert dgpcs["gfx1201"]["attribution"]["ok"] is True


def test_duplicate_merge_one_record():
    report = _load(MERGE)
    gpus = [d for d in report["devices"] if d["class"] == "dgpu"]
    assert len(gpus) == 1
    dev = gpus[0]
    assert dev["pci"] == "0000:03:00.0"
    assert dev["hip_index"] == 0
    assert dev["vulkan_index"] == 0
    assert dev["drm_card"] == "card1"
    assert set(dev["adapters"]) >= {"rocm", "vulkan", "sysfs"}
    assert dev["sightings"] == 3


def test_name_string_does_not_classify_igpu():
    klass, evidence = classify_device({
        "kind": "gpu",
        "name": "AMD Radeon RX 9070 XT",
        "vulkan_device_type": "INTEGRATED_GPU",
        "memory_kind": "shared",
        "kfd_apu": True,
        "pci_integrated": True,
    })
    assert klass == "igpu"
    assert evidence
    report = _load(NAME)
    assert report["devices"][0]["class"] == "igpu"
    assert "9070" in (report["devices"][0].get("name") or "")


def test_igpu_disabled_diff():
    before = _load(OWNER)
    after = _load(OWNER_OFF)
    igpu = [d for d in after["devices"] if d["class"] == "igpu"][0]
    assert igpu["status"] == "disabled"
    diff = after.get("diff") or diff_inventories(before, after)
    changed = {row["stable_id"]: row for row in diff.get("changed") or []}
    igpu_id = igpu["stable_id"]
    assert igpu_id in changed
    assert changed[igpu_id]["changes"]["status"]["before"] == "available"
    assert changed[igpu_id]["changes"]["status"]["after"] == "disabled"


def test_npu_system_records_unsupported_wall():
    report = _load(NPU)
    npus = [d for d in report["devices"] if d["class"] == "npu"]
    assert len(npus) == 1
    assert npus[0]["status"] == "unsupported"
    assert npus[0]["walls"]
    assert "npu0" in npus[0]["aliases"]


def test_unified_soc_class():
    report = _load(SOC)
    classes = {d["class"] for d in report["devices"]}
    assert "soc-unified" in classes
    assert "cpu" in classes
    assert "npu" in classes
    soc = [d for d in report["devices"] if d["class"] == "soc-unified"][0]
    assert soc["memory"]["kind"] == "unified"


def test_headless_partial_statuses():
    report = _load(PARTIAL)
    statuses = {d["status"] for d in report["devices"]}
    assert "disabled" in statuses
    assert "driver-missing" in statuses
    assert "passthrough" in statuses
    assert "available" in statuses


def test_selection_device_class_system_dry_run():
    report = _load(OWNER)
    one = resolve_selection(report, device="igpu")
    assert one["n_selected"] == 1
    assert one["selected"][0]["class"] == "igpu"
    gpus = resolve_selection(report, device_class="gpu")
    assert gpus["n_selected"] == 3
    system = resolve_selection(report, system=True)
    plan = plan_runs(report, system, concurrent=False, dry_run=True)
    assert plan["serial"] is True
    assert plan["n_devices"] == 4
    cpu_plan = [d for d in plan["devices"] if d["class"] == "cpu"][0]
    gpu_plan = [d for d in plan["devices"] if d["class"] == "dgpu"][0]
    assert "insn_lat" in cpu_plan["families"]
    assert "graphics_pipeline" in gpu_plan["families"]
    assert "insn_lat" not in gpu_plan["families"]
    conc = plan_runs(report, system, concurrent=True, dry_run=True)
    assert conc["concurrent"] is True
    assert conc["interference"]["family"] == "interference"
    assert "power" in conc["interference"]["shared"]


def test_cli_inventory_table_and_json(capsys, tmp_path):
    rc = anychip_cli.main([
        "inventory", "--fixtures", str(OWNER)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "igpu" in out
    assert "dgpu" in out
    assert "gfx1201" in out
    assert "gfx1036" in out
    assert "BLOCKED is not a status" in out
    assert "status: BLOCKED" not in out
    rc = anychip_cli.main([
        "inventory", "--fixtures", str(OWNER), "--json",
        "--out", str(tmp_path / "inventory.json")])
    assert rc == 0
    payload = json.loads((tmp_path / "inventory.json").read_text(encoding="utf-8"))
    assert payload["n_devices"] == 4
    rc = anychip_cli.main([
        "inventory", "--fixtures", str(OWNER), "--device", "gpu0", "--dry-run"])
    assert rc == 0
    rc = anychip_cli.main([
        "inventory", "--fixtures", str(OWNER), "--class", "gpu", "--dry-run"])
    assert rc == 0
    rc = anychip_cli.main([
        "inventory", "--fixtures", str(OWNER), "--system", "--concurrent",
        "--dry-run"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "interference" in text


def test_scheduler_system_dry_run(tmp_path):
    rc = battery_scheduler.main([
        "--dry-run", "--system", "--fixtures", str(OWNER),
        "--out", str(tmp_path)])
    assert rc == 0
    plan = json.loads((tmp_path / "device-plan.json").read_text(encoding="utf-8"))
    assert plan["n_devices"] == 4
    rc = battery_scheduler.main([
        "--dry-run", "--device", "igpu", "--fixtures", str(OWNER),
        "--out", str(tmp_path / "one")])
    assert rc == 0
    plan = json.loads(
        (tmp_path / "one" / "device-plan.json").read_text(encoding="utf-8"))
    assert plan["n_devices"] == 1


def test_report_system_cards(tmp_path):
    rc = anychip_cli.main([
        "report", "--system", "--inventory-fixtures", str(OWNER),
        "--out", str(tmp_path)])
    assert rc == 0
    system = (tmp_path / "system.md").read_text(encoding="utf-8")
    assert "System summary" in system
    assert "igpu" in system
    assert "dgpu" in system
    profile = json.loads((ROOT / "chips" / "amd" / "gfx1201" / "profile.json").read_text(encoding="utf-8"))
    best = profile["substrate"]["swmmac_2_4_sparse"]["measured_eff_tops"]["iu4_16x16x64"]["settlement_best"]["eff_tops"]
    assert str(best) in system
    assert "NOT IN RECORDS" not in system
    cards = list(tmp_path.glob("pci-*.md")) + list(tmp_path.glob("cpu-*.md"))
    assert cards


def test_npu_stubs_are_walls_not_errors():
    from adapters.npu import AmdXdnaAdapter, AppleAneAdapter, IntelVpuAdapter, MetalAdapter
    for adapter in (AmdXdnaAdapter(), IntelVpuAdapter(), AppleAneAdapter(),
                    MetalAdapter()):
        listing = adapter.enumerate_devices()
        assert listing["status"] in ("ok", "wall")
        assert listing["status"] != "BLOCKED"
        probe = adapter.compile_and_run_probe("none")
        assert probe["status"] == "wall"
        assert "BLOCKED" not in json.dumps(probe)


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_sysfs_discrete_card_is_dgpu_not_igpu(tmp_path):
    """FIXTURE DATA sysfs tree: dedicated VRAM stays discrete."""
    from inventory.collect import live_pci_sightings, merge_sightings

    pci = tmp_path / "0000:03:00.0"
    _write(pci / "vendor", "0x1002\n")
    _write(pci / "device", "0x744c\n")
    _write(pci / "class", "0x030000\n")
    _write(pci / "boot_vga", "1\n")
    _write(pci / "mem_info_vram_total", "17163091968\n")
    _write(pci / "mem_info_gtt_total", "1024\n")
    _write(pci / "enable", "1\n")
    (pci / "ip_discovery").mkdir()
    sightings = live_pci_sightings(tmp_path)
    assert len(sightings) == 1
    assert sightings[0]["class_signals"]["memory_kind"] == "dedicated"
    assert sightings[0].get("name") in (None, "")
    devices = merge_sightings(sightings)
    assert devices[0]["class"] == "dgpu"
    assert devices[0]["family"] in ("rdna4", "unknown family")


def _sysfs_gpu(root, pci, *, device, boot_vga, vram, gtt, vendor="0x1002"):
    path = root / pci
    _write(path / "vendor", f"{vendor}\n")
    _write(path / "device", f"{device}\n")
    _write(path / "class", "0x030000\n")
    _write(path / "boot_vga", f"{boot_vga}\n")
    if vram is not None:
        _write(path / "mem_info_vram_total", f"{vram}\n")
    if gtt is not None:
        _write(path / "mem_info_gtt_total", f"{gtt}\n")
    _write(path / "enable", "1\n")
    return path


def test_sysfs_rx9070xt_is_dgpu(tmp_path):
    """FIXTURE DATA: RX 9070 XT, gfx1201, 16 GB VRAM stays discrete."""
    from inventory.collect import live_pci_sightings, merge_sightings

    pci_root = tmp_path / "pci"
    _sysfs_gpu(
        pci_root, "0000:03:00.0",
        device="0x744c", boot_vga="0",
        vram=17163091968, gtt=68719476736,
    )
    sightings = live_pci_sightings(pci_root)
    sightings.append({
        "source": "kfd",
        "adapter": "kfd",
        "kind": "gpu",
        "arch": "gfx1201",
        "pci": "0000:03:00.0",
        "vendor_id": "0x1002",
        "device_id": "0x744c",
        "class_signals": {"kind": "gpu", "arch": "gfx1201"},
    })
    devices = merge_sightings(sightings)
    assert len(devices) == 1
    assert devices[0]["class"] == "dgpu"
    assert devices[0]["arch"] == "gfx1201"
    assert devices[0]["memory"]["kind"] == "dedicated"


def test_sysfs_raphael_igpu_small_carveout_is_igpu(tmp_path):
    """FIXTURE DATA: Raphael gfx1036 reserved VRAM plus large GTT is igpu."""
    from inventory.collect import live_pci_sightings, merge_sightings

    pci_root = tmp_path / "pci"
    _sysfs_gpu(
        pci_root, "0000:0c:00.0",
        device="0x164e", boot_vga="0",
        vram=536870912, gtt=33285996544,
    )
    sightings = live_pci_sightings(pci_root)
    assert sightings[0]["class_signals"]["memory_kind"] == "shared"
    assert sightings[0]["class_signals"].get("pci_discrete") in (None, False)
    sightings.append({
        "source": "kfd",
        "adapter": "kfd",
        "kind": "gpu",
        "arch": "gfx1036",
        "pci": "0000:0c:00.0",
        "vendor_id": "0x1002",
        "device_id": "0x164e",
        "class_signals": {
            "kind": "gpu",
            "arch": "gfx1036",
            "kfd_apu": True,
        },
    })
    devices = merge_sightings(sightings)
    assert devices[0]["class"] == "igpu"
    assert devices[0]["class"] != "dgpu"
    assert devices[0]["arch"] == "gfx1036"


def test_sysfs_strix_halo_large_carveout_is_not_dgpu(tmp_path):
    """FIXTURE DATA: Strix Halo gfx1151 large carve-out is igpu/apu."""
    from inventory.collect import (
        live_kfd_sightings,
        live_pci_sightings,
        merge_sightings,
    )

    pci_root = tmp_path / "pci"
    _sysfs_gpu(
        pci_root, "0000:c5:00.0",
        device="0x1586", boot_vga="1",
        vram=68719476736, gtt=34359738368,
    )
    kfd_root = tmp_path / "kfd"
    node = kfd_root / "1"
    _write(node / "name", "gfx1151\n")
    _write(
        node / "properties",
        "\n".join([
            "simd_count 256",
            "cpu_cores_count 0",
            "gfx_target_version 110501",
            "vendor_id 4098",
            "device_id 5510",
            "location_id 50432",
            "domain 0",
            "hive_id 0",
            "local_mem_size 68719476736",
        ]) + "\n",
    )
    sightings = live_pci_sightings(pci_root) + live_kfd_sightings(kfd_root)
    devices = merge_sightings(sightings)
    gpu = [d for d in devices if d.get("pci") == "0000:c5:00.0"][0]
    assert gpu["class"] in ("igpu", "soc-unified")
    assert gpu["class"] != "dgpu"
    assert gpu["arch"] == "gfx1151"


def test_sysfs_missing_vram_is_not_treated_as_shared(tmp_path):
    from inventory.collect import live_pci_sightings, merge_sightings

    pci = tmp_path / "0000:03:00.0"
    _write(pci / "vendor", "0x1002\n")
    _write(pci / "device", "0x744c\n")
    _write(pci / "class", "0x030000\n")
    _write(pci / "boot_vga", "0\n")
    _write(pci / "mem_info_gtt_total", "8589934592\n")
    _write(pci / "enable", "1\n")
    sightings = live_pci_sightings(tmp_path)
    assert sightings[0]["class_signals"].get("memory_kind") in (None, "")
    devices = merge_sightings(sightings)
    assert devices[0]["class"] != "igpu"


def test_live_inventory_lists_cpu():
    report = collect_inventory()
    assert "BLOCKED" not in json.dumps(report)
    cpus = [d for d in report["devices"] if d["class"] == "cpu"]
    assert cpus
    assert cpus[0]["stable_id"].startswith("cpu:package:")


def test_module_cli_inventory():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "inventory",
         "--fixtures", str(OWNER)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "gfx1201" in proc.stdout
