"""Exposure-gap census tests. CPU-only; repo evidence and fixtures."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import exposure_gaps  # noqa: E402
import isa_diff  # noqa: E402
import report_card  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"
DEVICE_PASS = ROOT / "tests" / "fixtures" / "gaps" / "device-pass-has-builtin.txt"
HOST_ONLY = ROOT / "tests" / "fixtures" / "gaps" / "host-pass-only-no.txt"
RANK_FIXTURE = ROOT / "tests" / "fixtures" / "gaps" / "rank-rows.json"


def test_device_pass_has_builtin_beats_host_no():
    text = DEVICE_PASS.read_text(encoding="utf-8")
    rec = isa_diff.compiler_status_from_has_builtin(text)
    assert rec["status"] == "HAS"
    assert rec["pass"] == "device"
    assert rec["device_pass"] == "HAS"
    assert rec["host_pass"] == "NO"


def test_host_pass_only_no_is_unverified_not_none():
    text = HOST_ONLY.read_text(encoding="utf-8")
    rec = isa_diff.compiler_status_from_has_builtin(text)
    assert rec["status"] == "UNVERIFIED"
    assert rec["status"] != "NONE"
    assert "device-pass" in rec["note"]


def test_census_covers_every_isa_family():
    rows = isa_diff.census_families({})
    names = [r["family"] for r in rows]
    for fam in isa_diff.ISA_FAMILIES:
        assert fam in names
    for fam in isa_diff.EXPOSURE_SUBFAMILIES:
        assert fam in names
    for row in rows:
        assert row["silicon"]["status"] == "UNVERIFIED"
        assert row["compiler"]["status"] == "UNVERIFIED"
        assert row["library"]["status"] == "UNVERIFIED"
        assert "BLOCKED" not in json.dumps(row)


def test_left_on_table_refuses_mixed_kinds():
    raw = {"value": 10.0, "unit": "TOPS", "kind": "kernel_microbench"}
    lib = {"value": 36.295, "unit": "TOPS", "kind": "library_gemm"}
    lot = exposure_gaps.left_on_table(raw, lib)
    assert lot["status"] == "UNVERIFIED"
    assert lot["ratio"] is None
    assert "never mixed" in lot["reason"]
    same = exposure_gaps.left_on_table(
        {"value": 10.0, "unit": "TOPS", "kind": "kernel_microbench"},
        {"value": 4.0, "unit": "TOPS", "kind": "kernel_microbench"},
    )
    assert same["status"] == "measured"
    assert same["ratio"] == 2.5
    missing = exposure_gaps.left_on_table(raw, None)
    assert missing["status"] == "UNVERIFIED"


def test_rank_measured_ratio_then_unverified():
    fixture = json.loads(RANK_FIXTURE.read_text(encoding="utf-8"))
    ranked = sorted(fixture["rows"], key=exposure_gaps._rank_key)
    assert [r["id"] for r in ranked] == [
        "measured_high", "measured_low", "unverified_gap", "unverified_b"]


def test_gfx1201_gaps_seed_numbers_from_repo_evidence():
    report = exposure_gaps.build_gaps("gfx1201", root=ROOT)
    rows = {r["id"]: r for r in report["rows"]}
    iu4 = rows["v_wmma_iu4"]
    assert iu4["silicon"]["status"] == "HAS"
    assert iu4["compiler"]["status"] == "HAS"
    assert iu4["compiler"]["pass_checked"] == "device"
    assert iu4["library"]["status"] == "NONE"
    profile = json.loads((ROOT / "chips/amd/gfx1201/profile.json").read_text(encoding="utf-8"))
    iu4_cur = profile["substrate"]["iu4_wmma"]["settlement"]["feedback_matched_fb1"]["best_config_tops"]
    iu8_cur = profile["substrate"]["iu8_wmma"]["settlement"]["feedback_matched_fb1"]["best_config_tops"]
    sw_meas = profile["substrate"]["swmmac_2_4_sparse"]["measured_eff_tops"]
    assert iu4["raw"]["value"] == iu4_cur
    assert iu4["raw"]["kind"] == "kernel_microbench"
    assert iu4["counterpart_raw"]["value"] == iu8_cur
    assert iu4["library_path"]["value"] == 36.295
    assert iu4["library_path"]["kind"] == "library_gemm"
    assert iu4["library_path"]["path_status"] == "emulated"
    assert iu4["library_path"]["shape"] == "2048^3"
    assert iu4["left_on_table"]["status"] == "UNVERIFIED"
    assert iu4["raw"]["boundary"]["shape"]
    profile = json.loads((ROOT / "chips/amd/gfx1201/profile.json").read_text(encoding="utf-8"))
    assert profile["substrate"]["iu4_wmma"]["settlement"]["feedback_matched_fb1"]["best_config_tops"] == iu4_cur
    assert profile["cells"]["int4"]["measured"] == 36.295

    sw = rows["v_swmmac"]
    assert sw["compiler"]["status"] == "HAS"
    assert sw["library"]["status"] == "NONE"
    assert sw["silicon"]["variant_count"] == 11
    assert sw["raw"] is None
    assert sw["rollup"]["variant_count"] == 11
    assert sw["rollup"]["best_variant"] == "v_swmmac_i32_16x16x64_iu4"
    assert sw["rollup"]["best_variant_row"] == "v_swmmac_iu4"
    iu4_sparse = sw_meas["iu4_16x16x64"]["settlement_best"]["eff_tops"]
    measured_sparse = [
        r["id"] for r in report["rows"]
        if (r.get("raw") or {}).get("value") == iu4_sparse
    ]
    assert "v_swmmac_iu4" in measured_sparse
    assert rows["v_swmmac_iu4"]["raw"]["value"] == iu4_sparse
    assert rows["v_swmmac_iu8"]["raw"]["value"] == sw_meas["iu8_16x16x32"]["settlement_best"]["eff_tops"]
    assert rows["v_swmmac_f16"]["raw"]["value"] == sw_meas["f16_16x16x32"]["settlement_best"]["eff_tops"]
    assert rows["v_swmmac_fp8"]["raw"]["value"] == sw_meas["fp8_fp8_16x16x32"]["settlement_ilp4"]["eff_tops"]
    assert "F-18669-fp16tt2048" in rows
    finding = rows["F-18669-fp16tt2048"]
    assert finding["raw"]["value"] is not None
    assert finding["library_path"]["value"] is not None
    for key in ("v_swmmac", "v_swmmac_iu4", "v_swmmac_iu8",
                "v_swmmac_f16", "v_swmmac_fp8"):
        assert rows[key]["left_on_table"]["status"] == "UNVERIFIED"
        assert rows[key]["library_path"] is None

    ranks = [r["rank"] for r in report["rows"]]
    assert ranks == list(range(1, len(ranks) + 1))
    # No measured mixed-kind ratios, so every row is UNVERIFIED and
    # library-NONE + silicon-HAS seeds rank first.
    assert report["rows"][0]["library"]["status"] == "NONE"
    assert report["rows"][0]["silicon"]["status"] == "HAS"
    blob = json.dumps(report)
    assert "BLOCKED" not in blob
    for row in report["rows"]:
        if row["id"] == "F-18669-fp16tt2048":
            assert row["duplicate_search"]["status"] == "from_ledger"
            assert row["upstream"]["id"] == "F-18669-fp16tt2048"
            continue
        assert row["duplicate_search"]["status"] == "placeholder"
        assert "Nothing posted" in row["duplicate_search"]["note"]
        # Ledger currently has no INT4/SWMMAC finding.
        if row["id"].startswith(("v_wmma_iu4", "v_swmmac")):
            assert row["upstream"] is None
    for fam in ("v_mfma", "v_mmac", "v_smfmac"):
        rec = rows[fam]
        assert rec["silicon"]["status"] == "ABSENT"
        assert rec["silicon"]["display"] == "ABSENT (not in RDNA4 ISA)"
        assert rec["silicon"]["llvm_target"] == "gfx1201"
        urls = [s["url"] for s in rec["silicon"]["sources"]]
        assert any("rdna4-instruction-set-architecture" in u for u in urls)
        assert rec["rank"] > rows["v_wmma_iu4"]["rank"]
        assert rec["rank"] > rows["v_swmmac"]["rank"]


def test_cli_gaps_prints_table_and_writes_json(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "gaps", "gfx1201",
         "--out", str(tmp_path)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "v_wmma_iu4" in proc.stdout
    profile = json.loads((ROOT / "chips/amd/gfx1201/profile.json").read_text(encoding="utf-8"))
    current = profile["substrate"]["iu4_wmma"]["settlement"]["feedback_matched_fb1"]["best_config_tops"]
    sparse = profile["substrate"]["swmmac_2_4_sparse"]["measured_eff_tops"]["iu4_16x16x64"]["settlement_best"]["eff_tops"]
    assert str(current) in proc.stdout
    assert "36.295" in proc.stdout
    assert str(sparse) in proc.stdout
    assert "370.4" not in proc.stdout
    assert "F-18669-fp16tt2048" in proc.stdout or "FP16 2048" in proc.stdout
    assert "UNVERIFIED" in proc.stdout
    assert "NONE" in proc.stdout
    path = tmp_path / "gaps-rx-9070-xt.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["sku_id"] == "rx-9070-xt"
    assert data["rows"][0]["rank"] == 1


def test_report_card_exposure_section_fed_from_gaps():
    report = report_card.build_report("gfx1201", root=ROOT, fixtures=str(FIXTURE))
    gaps = exposure_gaps.build_gaps("gfx1201", root=ROOT)
    exposure_ids = [r["id"] for r in report["sections"]["exposure_gaps"]]
    gap_ids = [r["id"] for r in gaps["rows"]]
    assert exposure_ids == gap_ids
    assert "phase3_placeholder" not in exposure_ids
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert "Placeholder for Phase 3" not in md
    assert "Fed from" in md
    assert "v_wmma_iu4" in md or "INT4 WMMA iu4" in md
    profile = json.loads((ROOT / "chips" / "amd" / "gfx1201" / "profile.json").read_text(encoding="utf-8"))
    current = profile["substrate"]["iu4_wmma"]["settlement"]["feedback_matched_fb1"]["best_config_tops"]
    assert str(current) in md and str(current) in html
    assert "370.4" not in md and "370.4" not in html
    assert "library NONE" in md or "library exposure NONE" in md
    for row in report["rows"]:
        assert row["verdict"] != "BLOCKED"


def test_cpu_and_gfx1010_gaps_from_repo():
    cpu = exposure_gaps.build_gaps("9900x3d", root=ROOT)
    assert cpu["sku_id"] == "ryzen-9-9900x3d"
    assert all(r["left_on_table"]["status"] == "UNVERIFIED" for r in cpu["rows"])
    gfx1010 = exposure_gaps.build_gaps("gfx1010", root=ROOT)
    rows = {r["id"]: r for r in gfx1010["rows"]}
    assert rows["stock_fp16_library"]["library"]["status"] == "NONE"
    assert rows["stock_fp16_library"]["library_path"]["value"] == 2.866
    assert rows["stock_fp16_library"]["upstream"] is None
    # Per-arch: gfx1010 has no RDNA4 ABSENT map yet.
    assert rows["v_mfma"]["silicon"]["status"] == "UNVERIFIED"
    blob = json.dumps(cpu) + json.dumps(gfx1010)
    assert "BLOCKED" not in blob
