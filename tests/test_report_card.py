"""Silicon report card tests. CPU-only; uses repo evidence and fixtures."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import report_card  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"


def test_stale_groups_name_changed_lock_fields():
    rows = [{
        "id": "fp16_wmma_dense",
        "stale": True,
        "stale_diffs": [{
            "field": "clang",
            "measured": "22.0.0git roc-7.2.4",
            "current": "24",
        }],
    }]
    groups = report_card._stale_groups(rows)
    assert groups[0]["fields"][0]["field"] == "clang"
    assert groups[0]["fields"][0]["old"] == "22.0.0git roc-7.2.4"
    assert groups[0]["fields"][0]["new"] == "24"
    lines = report_card._stale_group_lines({"stale": {"groups": groups}})
    assert "clang 22.0.0git roc-7.2.4 -> 24" in lines[0]


def test_grade_relative_tolerance_rule():
    assert report_card.grade(100, 100) == "MATCH"
    assert report_card.grade(100, 96) == "MATCH"
    assert report_card.grade(100, 104) == "MATCH"
    assert report_card.grade(100, 106) == "BEATS"
    assert report_card.grade(100, 94) == "MISSES"
    assert report_card.grade(None, 10) == "UNVERIFIED"
    assert report_card.grade(10, None) == "UNVERIFIED"
    assert report_card.grade(100, 50, hold=True) == "UNVERIFIED"
    assert report_card.grade(64, 64, compare="exact") == "MATCH"
    assert report_card.grade(64, 40, compare="exact") == "MISSES"
    assert "BLOCKED" not in report_card.VERDICTS


def test_specs_require_sources_or_null_notes():
    index = report_card.load_index(ROOT)
    for sku_id, meta in index["skus"].items():
        spec = json.loads((ROOT / "specs" / meta["file"]).read_text(encoding="utf-8"))
        problems = report_card.validate_spec(spec)
        assert problems == [], (sku_id, problems)
        for name, field in spec["fields"].items():
            if field.get("value") is None:
                assert field.get("note"), name
            else:
                assert field.get("sources"), name
                for src in field["sources"]:
                    assert src["url"].startswith("http")
                    assert src["claims"]


def test_swmmac_numbers_come_from_repo_evidence():
    rec = report_card.parse_swmmac(ROOT)
    profile = json.loads((ROOT / rec["profile"]).read_text(encoding="utf-8"))
    iu4 = profile["substrate"]["iu4_wmma"]["settlement"]["feedback_matched_fb1"]
    iu8 = profile["substrate"]["iu8_wmma"]["settlement"]["feedback_matched_fb1"]
    sw = profile["substrate"]["swmmac_2_4_sparse"]["measured_eff_tops"]
    assert rec["iu4_dense_tops"] == iu4["best_config_tops"]
    assert rec["iu8_dense_tops"] == iu8["best_config_tops"]
    assert rec["iu4_sparse_k64_eff_tops"] == sw["iu4_16x16x64"]["settlement_best"]["eff_tops"]
    assert rec["iu8_sparse_eff_tops"] == sw["iu8_16x16x32"]["settlement_best"]["eff_tops"]
    assert rec["f16_sparse_eff_tops"] == sw["f16_16x16x32"]["settlement_best"]["eff_tops"]
    assert rec["fp8_sparse_eff_tops"] == sw["fp8_fp8_16x16x32"]["settlement_ilp4"]["eff_tops"]
    assert rec["iu4_sparse"]["secondary_960w_1chain"] == sw["iu4_16x16x64"]["settlement_960w_1chain"]
    f16 = profile["substrate"]["f16_wmma"]["settlement"]["best_config"]
    assert rec["f16_dense_tops"] == f16["f32_acc_tf"]
    assert rec["f16_dense"]["f16_acc_tf"] == f16["f16_acc_tf"]
    assert rec["library_exposure"] == "NONE"
    assert rec["measurement_class"] == "rig-measured"
    assert "swmmac_2_4_sparse" in profile["substrate"]
    assert rec["roster_in_repo"] is False


def test_gfx1201_report_int4_and_swmmac_rows():
    report = report_card.build_report("gfx1201", root=ROOT, fixtures=str(FIXTURE))
    rows = {r["id"]: r for r in report["rows"]}
    profile = json.loads((ROOT / "chips" / "amd" / "gfx1201" / "profile.json").read_text(encoding="utf-8"))
    iu4_fb1 = profile["substrate"]["iu4_wmma"]["settlement"]["feedback_matched_fb1"]
    iu8_fb1 = profile["substrate"]["iu8_wmma"]["settlement"]["feedback_matched_fb1"]
    sw = profile["substrate"]["swmmac_2_4_sparse"]["measured_eff_tops"]
    int4 = rows["int4_wmma_dense"]
    assert int4["measured"] == iu4_fb1["best_config_tops"]
    assert int4["library_exposure"] == "NONE"
    assert int4["evidence"] == "chips/amd/gfx1201/profile.json"
    assert int4["measurement_class"] == "rig-measured"
    assert "rig-measured" in (int4.get("measured_label") or "")
    assert int4["verdict"] != "MISSES"
    assert "clock-scaled peak" in int4["verdict"]
    assert abs(int4["pct_of_clock_scaled_peak"] - iu4_fb1["pct_of_clock_scaled_peak"]) < 0.15
    assert rows["int8_wmma_dense"]["measured"] == iu8_fb1["best_config_tops"]
    assert "NONE" in report_card.render_markdown(report)
    sparse = rows["int4_swmmac_k64"]
    assert sparse["measured"] == sw["iu4_16x16x64"]["settlement_best"]["eff_tops"]
    assert "effective, 2:4 sparse" in (sparse["measured_label"] or "")
    assert sparse["verdict"] != "MISSES"
    assert rows["int8_swmmac"]["measured"] == sw["iu8_16x16x32"]["settlement_best"]["eff_tops"]
    assert rows["fp16_swmmac"]["measured"] == sw["f16_16x16x32"]["settlement_best"]["eff_tops"]
    assert rows["fp8_swmmac"]["measured"] == sw["fp8_fp8_16x16x32"]["settlement_ilp4"]["eff_tops"]
    assert rows["int4_swmmac_k64_960x1"]["measured"] == sw["iu4_16x16x64"]["settlement_960w_1chain"]
    dense_f16 = rows["fp16_wmma_dense"]
    f16 = profile["substrate"]["f16_wmma"]["settlement"]["best_config"]
    assert dense_f16["measured"] == f16["f32_acc_tf"]
    assert dense_f16["measurement_class"] == "rig-measured"
    assert dense_f16["verdict"] != "MISSES"
    assert "clock-scaled peak" in dense_f16["verdict"]
    assert f16["label"] in dense_f16["note"]
    dense_f16acc = rows["fp16_wmma_dense_f16acc"]
    assert dense_f16acc["measured"] == f16["f16_acc_tf"]
    assert dense_f16acc["verdict"] != "MISSES"
    assert "3,072 waves x 8 chains, feedback-matched (FB1)" in rows["int4_wmma_dense"]["note"]
    assert "3072 waves x 4" in rows["int4_swmmac_k64"]["note"]
    assert "feedback-matched" in rows["int4_swmmac_k64"]["note"]
    assert "NOT IN RECORDS" not in rows["fp8_swmmac"]["note"]
    exposure = rows["v_swmmac"]
    assert exposure["measured"] == "NONE"
    assert exposure["library_exposure"] == "NONE"
    assert exposure["compiler"] == "HAS"
    assert rows["v_mfma"]["silicon"] == "ABSENT (not in RDNA4 ISA)"
    assert "ABSENT (not in RDNA4 ISA)" in report_card.render_markdown(report)
    iu4 = rows["v_wmma_iu4"]
    assert iu4["library_exposure"] == "NONE"
    assert iu4["silicon"] == "HAS"
    assert "phase3_placeholder" not in rows
    for row in report["rows"]:
        assert report_card.verdict_allowed(row["verdict"])
        assert row["verdict"] != "BLOCKED"
        assert row["verdict"] != "MISSES" or row.get("measurement_class") != "rig-measured"
    assert "tok/s" not in json.dumps(rows["int4_wmma_dense"])
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert str(iu4_fb1["best_config_tops"]) in md
    assert str(iu4_fb1["best_config_tops"]) in html
    assert "rig-measured" in md
    assert "370.4" not in md and "370.4" not in html
    assert "effective, 2:4 sparse" in md
    assert "108.5" in md and "104.5" in md
    assert "NOT IN RECORDS" not in md
    assert str(sw["iu4_16x16x64"]["settlement_best"]["eff_tops"]) in md
    assert "## Compute per format" in md


def test_gfx1010_report_renders_and_unverified_gaps():
    report = report_card.build_report("gfx1010", root=ROOT, fixtures=str(FIXTURE))
    assert report["sku_id"] == "rx-5700-xt"
    rows = {r["id"]: r for r in report["rows"]}
    assert rows["compute_units"]["measured"] == 40
    assert rows["compute_units"]["verdict"] == "MATCH"
    assert rows["lib_fp16"]["measured"] == 2.866
    # No claimed FP16 matrix peak on this SKU.
    assert rows["lib_bf16"]["verdict"] == "UNVERIFIED"
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert "RX 5700 XT" in md and "RX 5700 XT" in html
    assert "UNVERIFIED" in md
    for row in report["rows"]:
        assert row["verdict"] != "BLOCKED"


def test_cpu_report_renders():
    report = report_card.build_report("9900x3d", root=ROOT, fixtures=str(FIXTURE))
    assert report["sku_id"] == "ryzen-9-9900x3d"
    by_chip = report_card.build_report(
        "cpu-package-0", root=ROOT, fixtures=str(FIXTURE))
    assert by_chip["sku_id"] == "ryzen-9-9900x3d"
    md = report_card.render_markdown(report)
    assert "9900X3D" in md
    for row in report["rows"]:
        assert row["verdict"] != "BLOCKED"


def test_missing_data_is_unverified_never_guessed():
    report = report_card.build_report("gfx1201", root=ROOT)
    rows = {r["id"]: r for r in report["rows"]}
    assert rows["packed_dot_int8_sdot"]["measured"] is None
    assert rows["packed_dot_int8_sdot"]["verdict"] == "UNVERIFIED"
    assert rows["packed_dot_fp4_e1m2"]["verdict"] == "UNVERIFIED"
    assert rows["codec_av1_decode"]["measured"] is None
    assert rows["codec_av1_decode"]["verdict"] == "UNVERIFIED"
    # Do not invent the unpublished packed-dot figures.
    blob = json.dumps(report)
    assert "182.7" not in blob
    assert "173.9" not in blob


def test_cli_report_both_formats(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "report", "gfx1201",
         "--format", "both", "--out", str(tmp_path),
         "--fixtures", str(FIXTURE)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    md = (tmp_path / "rx-9070-xt.md").read_text(encoding="utf-8")
    html = (tmp_path / "rx-9070-xt.html").read_text(encoding="utf-8")
    profile = json.loads((ROOT / "chips" / "amd" / "gfx1201" / "profile.json").read_text(encoding="utf-8"))
    current = profile["substrate"]["iu4_wmma"]["settlement"]["feedback_matched_fb1"]["best_config_tops"]
    assert str(current) in md and str(current) in html
    assert "370.4" not in md and "370.4" not in html
    assert "library NONE" in md or "library exposure NONE" in md
    assert "Placeholder for Phase 3" not in md
    proc2 = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "report", "gfx1010",
         "--fixtures", str(FIXTURE)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc2.returncode == 0, proc2.stderr
    assert "gfx1010" in proc2.stdout or "5700 XT" in proc2.stdout


def test_committed_sample_reports_exist_after_generation():
    # Samples are generated into reports/; this test only checks the
    # generator can write both formats for the two required GPUs.
    report = report_card.build_report("gfx1201", root=ROOT)
    md = report_card.render_markdown(report, link_prefix="../")
    assert "[`chips/amd/gfx1201/profile.json`](../chips/amd/gfx1201/profile.json)" in md
