"""Phase 8 platform probe harness tests. CPU-only.

Fixture files under tests/fixtures/platform_probes/ are labelled
FIXTURE DATA. They are not measurements. Live owner-rig runs are
the owner's step. Destructive hang tests default off.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import battery_scheduler as bs  # noqa: E402
import platform_probes  # noqa: E402
import report_card  # noqa: E402
from platform_probes import error_recovery, nvme_usb4, pcie_dma  # noqa: E402
from platform_probes import perf_per_watt, power_transients, thermals  # noqa: E402
from platform_probes.common import (  # noqa: E402
    FAMILIES,
    LIVE_COMMANDS,
    find_hang_repro,
    parse_fio_json,
    perf_per_watt as perf_ratio,
    theoretical_pcie_gbs,
)
from platform_probes.live_run import run_smoke  # noqa: E402
from platform_probes.report import (  # noqa: E402
    attach_perf_per_watt,
    platform_section,
)

FIX = ROOT / "tests" / "fixtures" / "platform_probes"
FIXTURE_ADAPTERS = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"


def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def test_fixture_files_are_labelled_not_measurements():
    readme = (FIX / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in readme
    for path in FIX.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data.get("fixture") is True, path.name
        assert "FIXTURE DATA" in data.get("label", ""), path.name


def test_families_listed_and_no_blocked():
    assert platform_probes.FAMILIES == FAMILIES
    blob = json.dumps(list(FAMILIES))
    assert "BLOCKED" not in blob
    cells = platform_probes.platform_probe_cells()
    assert cells
    assert "BLOCKED" not in json.dumps(cells)


def test_pcie_theoretical_bandwidth_and_fixture_dma():
    # Gen4 x16 theoretical unidirectional payload is 16 GT/s * 128/130 / 8 * 16.
    gbs = theoretical_pcie_gbs(16.0, 16)
    assert gbs is not None
    assert abs(gbs - (16000.0 * (128.0 / 130.0) / 8.0 * 16) / 1000.0) < 1e-9
    rec = pcie_dma.score_fixture(_load("pcie_dma.json"))
    assert rec["fixture"] is True
    assert rec["status"] == "ok"
    assert rec["metrics"]["h2d_pinned_gbs"] == 12.0
    assert rec["metrics"]["h2d_pageable_gbs"] == 8.0
    link = rec["metrics"]["links"][0]
    assert link["current_gt_s"] == 16.0
    assert link["current_width"] == 16
    assert rec["metrics"]["lspci_links"]
    assert "BLOCKED" not in json.dumps(rec)


def test_nvme_usb4_fixture_and_fio_readonly_guard():
    rec = nvme_usb4.score_fixture(_load("nvme_usb4.json"))
    assert rec["metrics"]["nvme"]["read_bw_mbs"] == 1000.0
    assert rec["metrics"]["usb4"]["read_bw_mbs"] == 2000.0
    parsed = parse_fio_json(_load("nvme_usb4.json")["fio_json"])
    assert parsed["read_bw_mbs"] == 1000.0
    nvme_usb4.refuse_unsafe_fio([
        "fio", "--readonly", "--rw=read", "--filename=/tmp/anychip-fio.bin"])
    try:
        nvme_usb4.refuse_unsafe_fio([
            "fio", "--rw=write", "--filename=/tmp/anychip-fio.bin"])
        raised = False
    except ValueError:
        raised = True
    assert raised
    try:
        nvme_usb4.refuse_unsafe_fio([
            "fio", "--readonly", "--rw=read", "--filename=/dev/nvme0n1"])
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_power_fixture_does_not_claim_ms_scale_when_sensor_is_slower():
    rec = power_transients.score_fixture(_load("power_transients.json"))
    assert rec["metrics"]["idle_w"] == 10.0
    assert rec["metrics"]["peak_w"] == 40.0
    assert rec["metrics"]["ramp_w"] == 25.0
    assert rec["metrics"]["ms_scale_claimed"] is False
    assert rec["metrics"]["update"]["interval_s"] == 0.100
    assert "12V-2x6" in rec["note"]
    assert "PMLog" in rec["note"]
    assert rec["metrics"]["windows_pmlog_9070_power"] == (
        "not_exposed_on_owner_windows_driver")


def test_thermals_classify_and_throttle_onset():
    rec = thermals.score_fixture(_load("thermals.json"))
    assert rec["metrics"]["edge_c"] == 40.0
    assert rec["metrics"]["junction_c"] == 50.0
    assert rec["metrics"]["memory_c"] == 45.0
    assert rec["metrics"]["throttle"]["behavior"] == "clock_drop_observed"
    assert rec["metrics"]["throttle"]["onset"]["clock_mhz"] == 1800.0
    from platform_probes.common import classify_temp_label
    assert classify_temp_label("edge") == "edge"
    assert classify_temp_label("junction") == "junction"
    assert classify_temp_label("hotspot") == "junction"
    assert classify_temp_label("mem") == "memory"


def test_error_recovery_fixture_and_destructive_default_off():
    rec = error_recovery.score_fixture(_load("error_recovery.json"))
    assert rec["metrics"]["clean_recovery"] is True
    assert rec["metrics"]["destructive_default"] == "off"
    assert rec["metrics"]["destructive_allowed"] is False
    hits = find_hang_repro(ROOT)
    # Source grep: no hipMemcpy2DAsync hang repro is committed in this tree.
    assert hits == []
    live = (ROOT / "platform_probes" / "LIVE.md").read_text(encoding="utf-8")
    assert "--allow-destructive" in live
    assert "default off" in live.lower() or "Default path is non-destructive" in live


def test_perf_per_watt_only_when_both_numbers_exist():
    rec = perf_per_watt.score_fixture(_load("perf_per_watt.json"))
    rows = {r["format"]: r for r in rec["metrics"]["formats"]}
    assert rows["lib_fp32"]["perf_per_watt"] == 0.1
    assert rows["lib_fp16"]["perf_per_watt"] is None
    assert rows["lib_fp16"]["verdict"] == "UNVERIFIED"
    assert perf_ratio(10.0, 100.0) == 0.1
    assert perf_ratio(10.0, None) is None
    compute = [
        {"section": "compute", "id": "lib_fp32", "measured": 10.0},
        {"section": "compute", "id": "lib_fp16", "measured": 20.0},
        {"section": "memory", "id": "memory_bandwidth", "measured": 1.0},
    ]
    attach_perf_per_watt(compute, power_by_format={"lib_fp32": 100.0})
    assert compute[0]["perf_per_watt"] == 0.1
    assert compute[1]["perf_per_watt"] is None
    assert compute[1]["perf_per_watt_verdict"] == "UNVERIFIED"
    assert "perf_per_watt" not in compute[2]


def test_report_card_platform_section_unverified_without_live_records():
    report = report_card.build_report(
        "gfx1201", root=ROOT, fixtures=str(FIXTURE_ADAPTERS))
    section = report["platform"]
    assert section["title"] == "Platform"
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert "## Platform" in md
    assert "Platform" in html
    assert "UNVERIFIED" in md
    assert "12V-2x6" in md
    blob = json.dumps(report)
    assert "BLOCKED" not in blob
    # Fixture stand-in numbers must not land on the default card.
    assert "FIXTURE DATA" not in md
    for row in section["rows"]:
        assert row["verdict"] == "UNVERIFIED"
        assert row["measured"] is None
    compute = [r for r in report["rows"] if r["section"] == "compute"]
    assert compute
    for row in compute:
        assert "perf_per_watt" in row
        if row.get("perf_per_watt") is None:
            assert row.get("perf_per_watt_verdict") == "UNVERIFIED"
    assert "Perf/W" in md


def test_report_card_fills_platform_from_records_when_allowed():
    spec = report_card.resolve_sku("gfx1201", ROOT)
    standin = _load("records-live-standin.json")
    filled = platform_section(
        spec, root=ROOT, records=standin, allow_fixture=True)
    by_id = {r["id"]: r for r in filled["rows"]}
    assert by_id["pcie_h2d_pinned"]["measured"] == 12.0
    refused = platform_section(spec, root=ROOT, records=standin)
    refused_ids = {r["id"]: r for r in refused["rows"]}
    assert refused_ids["pcie_h2d_pinned"]["measured"] is None


def test_cpu_and_5700_cards_also_render_platform():
    for device in ("gfx1010", "9900x3d"):
        report = report_card.build_report(
            device, root=ROOT, fixtures=str(FIXTURE_ADAPTERS))
        assert report["platform"]["title"] == "Platform"
        md = report_card.render_markdown(report)
        assert "## Platform" in md
        assert "BLOCKED" not in md


def test_smoke_runs_on_this_host_without_inventing_gpu_numbers(tmp_path):
    bundle = run_smoke(device="gfx1201", out_dir=tmp_path)
    assert bundle["smoke"] is True
    assert bundle["fixture"] is False
    assert set(bundle["families"]) == set(FAMILIES)
    for name, rec in bundle["families"].items():
        assert rec["status"] in ("ok", "wall"), (name, rec)
        assert rec.get("fixture") is not True
        assert "BLOCKED" not in json.dumps(rec)
    saved = json.loads((tmp_path / "platform-rx-9070-xt.json").read_text())
    assert saved["smoke"] is True


def test_cli_lists_live_commands_and_scheduler_catalog(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "platform_probes", "list"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    for name in FAMILIES:
        assert name in proc.stdout
        assert LIVE_COMMANDS[name] in proc.stdout
    proc2 = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "platform-probes", "list"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc2.returncode == 0, proc2.stderr
    proc3 = subprocess.run(
        [sys.executable, str(ROOT / "battery_scheduler.py"),
         "--dry-run", "--catalog", "platform-probes", "--out", str(tmp_path)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc3.returncode == 0, proc3.stderr
    assert "platform-probes" in bs.REGISTERED_CATALOGS


def test_live_docs_name_owner_rig_commands():
    text = (ROOT / "platform_probes" / "LIVE.md").read_text(encoding="utf-8")
    assert "gfx1201" in text
    assert "gfx1010" in text
    assert "9900x3d" in text
    assert "12V-2x6" in text
    assert "power1_average" in text
    assert "--readonly" in text
    assert "hipMemcpy2DAsync" in text
    for family in FAMILIES:
        assert family in text
