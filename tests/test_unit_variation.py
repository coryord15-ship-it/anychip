"""Phase 9 unit variation and census tests. CPU-only.

Fixture files under tests/fixtures/unit_variation/ are labelled
FIXTURE DATA. They are not measurements. Live owner-rig runs are
the owner's step. Census and sensors are read-only.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import report_card  # noqa: E402
import unit_variation  # noqa: E402
from unit_variation.census import (  # noqa: E402
    EXPECTATIONS,
    census_device,
    parse_kfd_properties,
    parse_rocminfo_census,
    parse_vulkan_shader_cores,
    score_census_fixture,
)
from unit_variation.common import (  # noqa: E402
    LIVE_COMMANDS,
    hash_serial,
    refuse_write_argv,
)
from unit_variation.report import variation_section  # noqa: E402
from unit_variation.schema import sanitize_sample, validate_sample  # noqa: E402
from unit_variation.stats import percentile, summarize_samples, summarize_values  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "unit_variation"
FIXTURE_ADAPTERS = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"


def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def _text(name):
    return (FIX / name).read_text(encoding="utf-8")


def _census_payload(name):
    payload = _load(name)
    if payload.get("rocminfo_file"):
        payload["rocminfo"] = _text(payload["rocminfo_file"])
    if payload.get("vulkaninfo_file"):
        payload["vulkaninfo"] = _text(payload["vulkaninfo_file"])
    if payload.get("cpuinfo_file"):
        payload["cpuinfo"] = _text(payload["cpuinfo_file"])
    if payload.get("kfd_root"):
        payload["kfd_root"] = str(FIX / payload["kfd_root"])
    if payload.get("drm_root"):
        payload["drm_root"] = str(FIX / payload["drm_root"])
    if payload.get("sys_cpu_root"):
        payload["sys_cpu_root"] = str(FIX / payload["sys_cpu_root"])
    return payload


def test_fixture_files_are_labelled_not_measurements():
    readme = (FIX / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in readme
    for path in FIX.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data.get("fixture") is True, path.name
        assert "FIXTURE DATA" in data.get("label", ""), path.name
        blob = json.dumps(data)
        assert "BLOCKED" not in blob


def test_schema_file_and_docs_exist():
    schema = json.loads((ROOT / "samples" / "schema.json").read_text())
    assert schema["properties"]["serial_hash"]["pattern"] == "^sha256:[0-9a-f]{64}$"
    readme = (ROOT / "samples" / "README.md").read_text(encoding="utf-8")
    assert "serial_hash" in readme
    assert "Phase 10" in readme
    assert "community" in readme
    assert "Never a raw serial" in readme or "never a raw serial" in readme.lower()


def test_raw_serial_is_hashed_and_dropped():
    raw = _load("raw-serial-ingest.json")
    sample = sanitize_sample(raw)
    expected = "sha256:" + hashlib.sha256(
        b"FIXTURE-RAW-SERIAL-DO-NOT-STORE").hexdigest()
    assert sample["serial_hash"] == expected
    assert "serial" not in sample
    blob = json.dumps(sample)
    assert "FIXTURE-RAW-SERIAL-DO-NOT-STORE" not in blob
    assert hash_serial("abc") == (
        "sha256:" + hashlib.sha256(b"abc").hexdigest())
    problems = validate_sample(sample)
    assert problems == []


def test_community_unsigned_sample_is_accepted_by_schema():
    sample = sanitize_sample(_load("community-unsigned.json"))
    assert sample["origin"] == "community"
    assert sample["community"]["signature"] is None
    assert sample["community"]["signing_status"] == "phase10_pending"
    assert validate_sample(sample) == []
    owner = _load("samples-three.json")["samples"]
    stats_default = summarize_samples(
        owner + [sample], sku_id="rx-9070-xt")
    assert stats_default["n_samples"] == 3
    assert stats_default["skipped_community_unsigned"] == 1
    stats_incl = summarize_samples(
        owner + [sample], sku_id="rx-9070-xt", include_community=True)
    assert stats_incl["n_samples"] == 4


def test_stats_mean_stdev_minmax_percentiles_exact():
    summary = summarize_values([1900, 2000, 2100])
    assert summary["n"] == 3
    assert summary["mean"] == 2000.0
    assert summary["stdev"] == 100.0
    assert summary["min"] == 1900.0
    assert summary["max"] == 2100.0
    assert summary["p50"] == 2000.0
    assert summary["p90"] == 2080.0
    assert summary["p99"] == 2098.0
    assert percentile([8, 10, 12], 50) == 10.0
    assert abs(percentile([8, 10, 12], 90) - 11.6) < 1e-12
    bundle = _load("samples-three.json")
    stats = summarize_samples(bundle["samples"], sku_id="rx-9070-xt")
    clock = stats["metrics"]["clock_mhz"]
    assert clock["mean"] == 2000.0
    assert clock["stdev"] == 100.0
    assert clock["min"] == 1900.0
    assert clock["max"] == 2100.0
    volt = stats["metrics"]["voltage_mv"]
    assert volt["mean"] == 1000.0
    leak = stats["metrics"]["leakage_proxy_w"]
    assert leak["mean"] == 50.0
    assert leak["stdev"] == 5.0
    thr = stats["metrics"]["throughput"]
    assert thr["mean"] == 10.0
    assert thr["stdev"] == 2.0
    assert stats["n_samples"] == 3
    one = summarize_values([42])
    assert one["stdev"] is None
    assert one["mean"] == 42.0


def test_census_rocminfo_kfd_vulkan_and_drm_fixtures():
    rec = score_census_fixture(_census_payload("census-gfx1201.json"))
    assert rec["fixture"] is True
    assert rec["status"] == "ok"
    assert rec["enabled_cus"] == 64
    assert rec["enabled_wgps"] == 32
    assert rec["enabled_ses"] == 4
    assert rec["claimed_cus"] == 64
    assert rec["fused_off"]["fused_off"] == 0
    assert rec["fused_off"]["full_enablement"] is True
    assert rec["reader_used"] == "rocminfo"
    assert rec["bios_version"] == "FIXTURE-VBIOS-9070"
    expected_hash = hash_serial("FIXTURE-UNIQUE-ID-9070")
    assert rec["serial_hash"] == expected_hash
    blob = json.dumps(rec)
    assert "FIXTURE-UNIQUE-ID-9070" not in blob
    assert "GPU-FIXTURE-1201" not in blob
    assert rec["expectation"]["die"] == "Navi 48"
    assert rec["expectation"]["enabled_cus"] == 64
    assert rec["read_only"] is True
    assert "BLOCKED" not in blob

    kfd = parse_kfd_properties(_text("kfd/nodes/1/properties"))
    # simd_count 128 / simd_per_cu 2 = 64 CUs; array_count 8 / 2 = 4 SEs
    assert kfd["enabled_cus"] == 64
    assert kfd["shader_engines"] == 4
    vk = parse_vulkan_shader_cores(_text("vulkaninfo-shader-core.txt"))
    assert vk["enabled_cus"] == 64
    roc = parse_rocminfo_census(_text("rocminfo-gfx1201.txt"), arch="gfx1201")
    assert roc["enabled_cus"] == 64
    assert roc["shader_engines"] == 4


def test_census_5700_and_kfd_fallback_and_fused_off():
    rec = score_census_fixture(_census_payload("census-gfx1010.json"))
    assert rec["enabled_cus"] == 40
    assert rec["enabled_wgps"] == 20
    assert rec["enabled_ses"] == 2
    assert rec["claimed_cus"] == 40
    assert rec["fused_off"]["fused_off"] == 0

    fallback = score_census_fixture(_census_payload("census-kfd-fallback.json"))
    assert fallback["enabled_cus"] == 64
    assert fallback["reader_used"] == "kfd_topology"
    assert fallback["fallbacks"]
    assert fallback["fallbacks"][0]["to"] == "kfd_topology"

    fused = score_census_fixture(_census_payload("census-fused-off.json"))
    assert fused["enabled_cus"] == 56
    assert fused["fused_off"]["fused_off"] == 8
    assert fused["fused_off"]["full_enablement"] is False


def test_cpu_census_fixture_cores_and_ccds():
    rec = score_census_fixture(_census_payload("census-cpu.json"))
    assert rec["kind"] == "cpu"
    assert rec["enabled_cores"] == 2
    assert rec["enabled_threads"] == 4
    assert rec["enabled_ccds"] == 2
    assert rec["claimed_cores"] == 12
    assert rec["fused_off"]["fused_off"] == 10
    assert rec["read_only"] is True
    assert "BLOCKED" not in json.dumps(rec)


def test_census_all_readers_missing_records_wall_not_blocked():
    rec = census_device("gfx1201", live=False)
    assert rec["status"] == "wall"
    assert rec["enabled_cus"] is None
    assert rec["emulation_path"]["needed"] is True
    assert rec["emulation_path"]["fixpack"] == "DRAFT - NOT POSTED"
    assert "BLOCKED" not in json.dumps(rec)


def test_read_only_refuses_write_commands():
    refuse_write_argv(["rocminfo"])
    refuse_write_argv(["cat", "/sys/class/drm/card0/device/pp_dpm_sclk"])
    raised = False
    try:
        refuse_write_argv(["rocm-smi", "--setperflevel", "high"])
    except ValueError:
        raised = True
    assert raised
    source = (ROOT / "unit_variation" / "census.py").read_text(encoding="utf-8")
    live = (ROOT / "unit_variation" / "live_run.py").read_text(encoding="utf-8")
    for blob in (source, live):
        assert "--setperflevel" not in blob
        assert "flash" not in blob.lower() or "flashing" in blob.lower()
    live_md = (ROOT / "unit_variation" / "LIVE.md").read_text(encoding="utf-8")
    assert "Read-only" in live_md or "read-only" in live_md
    assert "gfx1201" in live_md
    assert "gfx1010" in live_md
    assert "9900x3d" in live_md
    assert "Navi 48" in live_md
    assert "64 CUs" in live_md


def test_report_card_unit_variation_unverified_without_live_records():
    report = report_card.build_report(
        "gfx1201", root=ROOT, fixtures=str(FIXTURE_ADAPTERS))
    section = report["unit_variation"]
    assert section["title"] == "Unit variation"
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert "## Unit variation" in md
    assert "Unit variation" in html
    assert "Navi 48" in md
    assert "UNVERIFIED" in md
    blob = json.dumps(report)
    assert "BLOCKED" not in blob
    assert "FIXTURE DATA" not in md
    by_id = {r["id"]: r for r in section["rows"]}
    assert by_id["clock_spread"]["measured"] is None
    assert by_id["clock_spread"]["verdict"] == "UNVERIFIED"
    assert by_id["owner_expectation"]["measured"] is None
    assert "full Navi 48, 64 CUs" in by_id["owner_expectation"]["note"]


def test_report_card_fills_variation_from_records_when_allowed():
    spec = report_card.resolve_sku("gfx1201", ROOT)
    standin = _load("records-live-standin.json")
    filled = variation_section(
        spec, root=ROOT, records=standin, allow_fixture=True)
    by_id = {r["id"]: r for r in filled["rows"]}
    assert by_id["sample_count"]["measured"] == 3
    assert "mean=2000.0" in by_id["clock_spread"]["measured"]
    assert by_id["enabled_units"]["measured"] == 64
    refused = variation_section(spec, root=ROOT, records=standin)
    refused_ids = {r["id"]: r for r in refused["rows"]}
    assert refused_ids["sample_count"]["measured"] is None


def test_cpu_and_5700_cards_also_render_unit_variation():
    for device in ("gfx1010", "9900x3d"):
        report = report_card.build_report(
            device, root=ROOT, fixtures=str(FIXTURE_ADAPTERS))
        assert report["unit_variation"]["title"] == "Unit variation"
        md = report_card.render_markdown(report)
        assert "## Unit variation" in md
        assert "BLOCKED" not in md


def test_cli_lists_live_commands():
    proc = subprocess.run(
        [sys.executable, "-m", "unit_variation", "list"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    for sku, cmd in LIVE_COMMANDS.items():
        assert sku in proc.stdout
        assert cmd in proc.stdout
    proc2 = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "samples", "list"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc2.returncode == 0, proc2.stderr
    proc3 = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "census",
         "--device", "gfx1201", "--fixture",
         str(FIX / "census-gfx1201.json")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc3.returncode == 0, proc3.stderr
    census = json.loads(proc3.stdout)
    assert census["enabled_cus"] == 64
    assert census["fixture"] is True


def test_expectation_constant_matches_owner_rule():
    exp = EXPECTATIONS["rx-9070-xt"]
    assert exp["die"] == "Navi 48"
    assert exp["enabled_cus"] == 64
    spec = json.loads((ROOT / "specs" / "rx-9070-xt.json").read_text())
    assert spec["fields"]["compute_units"]["value"] == 64
    assert spec["fields"]["navi_codename"]["value"] is None
    assert unit_variation.LIVE_COMMANDS["rx-9070-xt"]
