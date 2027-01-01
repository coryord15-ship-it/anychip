"""Phase 7 CPU probe tests. Smoke compiles on generic x86 Linux.

Fixture numbers are FIXTURE DATA. They must never appear as 9900X3D
measurements on the report card. BLOCKED is not a status.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cpu_probe  # noqa: E402
import gen_llvm_znver5_sched  # noqa: E402
import report_card  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "cpu_probes" / "smoke-host.json"
ADAPTER_FIXTURE = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"


def test_families_are_listed():
    assert cpu_probe.CPU_PROBE_FAMILIES == (
        "insn_lat", "cache_lat", "membw", "c2c_lat",
        "avx512_cost", "boost_wake", "mitigation_cost",
    )
    cells = cpu_probe.cpu_probe_cells()
    assert [c["family"] for c in cells] == list(cpu_probe.CPU_PROBE_FAMILIES)
    blob = json.dumps(cells)
    assert "BLOCKED" not in blob


def test_errata_only_from_cited_guides_and_unverified_for_9900x3d():
    errata = cpu_probe.load_errata(ROOT)
    assert errata["status"] == "UNVERIFIED"
    assert errata["covering_guide"] is None
    assert errata["errata"] == []
    pubs = {g["publication"] for g in errata["guides_consulted"]}
    assert pubs == {"58251", "58730"}
    for guide in errata["guides_consulted"]:
        assert guide["covers_9900x3d"] is False
        assert guide["url"].startswith("http")
        assert "EPYC" in guide["products_named"]
    assert "BLOCKED" not in json.dumps(errata)


def test_mitigations_reader_linux_or_wall():
    rec = cpu_probe.read_mitigations()
    assert "BLOCKED" not in json.dumps(rec)
    if sys.platform.startswith("linux"):
        assert rec["entries"] or rec["walls"]
        if rec["entries"]:
            assert any(rec["entries"].values())
    else:
        assert rec["walls"]


def test_fixture_is_labelled_and_not_a_9900x3d_measurement():
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    readme = (FIXTURE.parent / "README.md").read_text(encoding="utf-8")
    assert data["label"] == "FIXTURE DATA"
    assert data["fixture"] is True
    assert data["is_9900x3d_measurement"] is False
    assert "FIXTURE DATA" in readme
    hint = cpu_probe.scheduler_hint_from(data)
    assert hint["status"] == "FIXTURE DATA"
    assert "9900X3D" not in json.dumps(data.get("ccd_comparison"))


def test_smoke_compiles_and_runs_on_this_host(tmp_path):
    report = cpu_probe.run_families(mode="smoke")
    assert report["mode"] == "smoke"
    assert report["is_9900x3d_measurement"] is False
    assert report["label"] in ("SMOKE", "LIVE-HOST")
    assert "BLOCKED" not in json.dumps(report)
    results = report["results"]
    for family in cpu_probe.CPU_PROBE_FAMILIES:
        rec = results[family]
        rows = rec if isinstance(rec, list) else [rec]
        assert rows, family
        for row in rows:
            assert row.get("status") in ("ok", "wall"), (family, row)
            if row.get("status") == "ok":
                parsed = row.get("parsed") or {}
                assert parsed.get("probe") == family or parsed.get("status") == "wall"
    insn = results["insn_lat"]
    if insn.get("status") == "ok":
        parsed = insn["parsed"]
        names = {(r["insn"], r["kind"]) for r in parsed["rows"]}
        assert ("add_r64_r64", "latency") in names
        assert ("add_r64_r64", "throughput") in names
        for row in parsed["rows"]:
            assert row["cycles_per_insn"] > 0
    out = cpu_probe.write_outputs(report, tmp_path)
    assert out.is_file()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["is_9900x3d_measurement"] is False


def test_report_card_has_ccd_comparison_and_unverified_rows():
    report = report_card.build_report(
        "9900x3d", root=ROOT, fixtures=str(ADAPTER_FIXTURE))
    section = report["cpu_probes"]
    assert section["title"] == "CPU probes / CCD comparison"
    cmp_ = section["ccd_comparison"]
    assert cmp_["layout"] == "vcache_vs_standard"
    assert "vcache_ccd" in cmp_ and "standard_ccd" in cmp_
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert "## CPU probes / CCD comparison" in md
    assert "V-Cache CCD" in md and "standard CCD" in md
    assert "UNVERIFIED" in md
    assert "CPU probes / CCD comparison" in html
    blob = json.dumps(report)
    assert "BLOCKED" not in blob
    # Fixture pointer-chase numbers must not be presented as measurements.
    assert "ccd-vcache-fixture" not in blob
    assert "FIXTURE-HOST" not in blob
    for row in section["rows"]:
        assert row["verdict"] == "UNVERIFIED"
        assert row["verdict"] != "BLOCKED"
    assert section["scheduler_hint"]["status"] == "UNVERIFIED"
    assert section["errata"]["status"] == "UNVERIFIED"


def test_llvm_draft_generator_marks_draft_and_invents_no_live_numbers(tmp_path):
    record = gen_llvm_znver5_sched.generate(None, out_dir=tmp_path)
    assert record["status"] == "DRAFT - NOT POSTED"
    assert record["live_9900x3d"] is False
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    status = (tmp_path / "STATUS.txt").read_text(encoding="utf-8")
    patch = (tmp_path / "znver5-sched-draft.patch").read_text(encoding="utf-8")
    assert "DRAFT - NOT POSTED" in readme
    assert status.strip() == "DRAFT - NOT POSTED"
    assert "DRAFT - NOT POSTED" in patch
    assert "UNVERIFIED" in readme
    assert "Znver4Model" in readme
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    rec2 = gen_llvm_znver5_sched.generate(fixture, out_dir=tmp_path / "fix")
    assert rec2["fixture"] is True
    text = (tmp_path / "fix" / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in text
    assert "not 9900X3D measurements" in text


def test_cli_and_scheduler_cpu_probe_hooks(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "anychip_cli.py"), "cpu-probe",
         "--list-families"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "insn_lat" in proc.stdout
    assert "mitigation_cost" in proc.stdout
    proc2 = subprocess.run(
        [sys.executable, str(ROOT / "battery_scheduler.py"),
         "--dry-run", "--cpu-probes", "--out", str(tmp_path / "plan")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc2.returncode == 0, proc2.stderr
    plan = json.loads((tmp_path / "plan" / "cpu-probes-plan.json").read_text())
    assert plan["families"] == list(cpu_probe.CPU_PROBE_FAMILIES)
    assert "BLOCKED" not in json.dumps(plan)


def test_committed_llvm_draft_exists_and_is_not_posted():
    draft = ROOT / "upstream-drafts" / "llvm-znver5-sched"
    assert (draft / "STATUS.txt").read_text(encoding="utf-8").strip() == (
        "DRAFT - NOT POSTED")
    readme = (draft / "README.md").read_text(encoding="utf-8")
    assert "DRAFT - NOT POSTED" in readme
    assert "Nothing in this directory has been posted" in readme
