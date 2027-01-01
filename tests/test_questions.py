"""Phase 12 question catalog, expander, ledgers, and scheduler axis.

Fixture catalog only: committed question text is absent. No invented
measurements. BLOCKED is not a status.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anychip_cli  # noqa: E402
import battery_scheduler as bs  # noqa: E402
import dtype_registry  # noqa: E402
import report_card  # noqa: E402
from questions.catalog import load_catalog, parse_ledger  # noqa: E402
from questions.expand import expand_all, expand_format  # noqa: E402
from questions.ledger import LEDGER_STATUSES, build_ledger  # noqa: E402
from questions.paths import catalog_presence  # noqa: E402
from questions.report import coverage_table, report_card_section  # noqa: E402
from questions.rules import DESIGNED_TAG_COUNTS, is_gemm_type  # noqa: E402
from questions.scheduler import gemm_filter_report, question_cells  # noqa: E402
from questions.walls import resolve_fp8_blocked  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "inventory" / "owner-rig.json"
REPORT_FIX = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"


def _fixture_root(tmp_path):
    """Repo slice with the ledger, but without the real catalog files."""
    import shutil
    root = tmp_path / "fixture-root"
    (root / "campaigns" / "fp8-2000").mkdir(parents=True)
    shutil.copy(ROOT / "dtype_registry.json", root / "dtype_registry.json")
    shutil.copy(
        ROOT / "campaigns" / "fp8-2000" / "LEDGER.md",
        root / "campaigns" / "fp8-2000" / "LEDGER.md",
    )
    return root


def _real_catalog_present():
    presence = catalog_presence(ROOT)
    return bool(presence.get("ideas") and presence.get("GRID-RULES.md"))


def test_fixture_readme_labelled():
    text = (ROOT / "questions" / "fixtures" / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in text
    for name in ("FORMAT-ROSTER.md", "GRID-RULES.md", "QUEUE.md"):
        body = (ROOT / "questions" / "fixtures" / name).read_text(encoding="utf-8")
        assert "FIXTURE DATA" in body


def test_real_catalog_files_absent_so_loader_uses_fixtures(tmp_path):
    root = _fixture_root(tmp_path)
    presence = catalog_presence(root)
    assert presence["real_catalog"] is False
    catalog = load_catalog(root=root)
    assert catalog["fixture"] is True
    assert catalog["source"] == "fixture"
    assert catalog["label"] == "FIXTURE DATA"
    assert catalog["n"] == 2000
    ids = [q["id"] for q in catalog["questions"]]
    assert ids[0] == "0001" and ids[-1] == "2000"
    assert len(set(ids)) == 2000
    families = {q["family"] for q in catalog["questions"]}
    assert len(families) == 22
    for question in catalog["questions"]:
        assert question["tag"] in DESIGNED_TAG_COUNTS
        assert "FIXTURE DATA" in question["text"]
        assert isinstance(question["applicability"], dict)
        for mode in question["applicability"].values():
            assert mode in ("as-is", "adapt", "format-only")
    assert catalog["tag_counts"] == DESIGNED_TAG_COUNTS
    ledger = parse_ledger(root / "campaigns" / "fp8-2000" / "LEDGER.md")
    assert sum(1 for r in ledger if r["campaign_status"] == "BLOCKED") == 183
    assert catalog["batch_pointer_rows"] == sum(
        1 for r in ledger if r["batch_pointer"])


def test_real_catalog_mode_when_campaign_data_exists():
    if not _real_catalog_present():
        return
    catalog = load_catalog(root=ROOT)
    assert catalog["fixture"] is False
    assert catalog["source"] in ("derived", "committed")
    assert catalog["n"] == 2000
    assert catalog["n_ideas"] == 2000
    assert all("FIXTURE DATA" not in q["text"] for q in catalog["questions"])
    if catalog["source"] == "derived":
        assert catalog["label"] == "DERIVED"
        prov = catalog["tag_provenance"]
        assert prov["tagger_version"]
        assert prov["grid_rules_sha256"]
        assert prov["derived_counts"]
        assert prov["designed_counts"]


def test_expander_per_format_sets_from_fixtures(tmp_path):
    catalog = load_catalog(root=_fixture_root(tmp_path))
    expansion = expand_all(catalog=catalog)
    registry = dtype_registry.load_registry()
    assert expansion["n_formats"] == len(registry["types"])
    assert expansion["fixture"] is True
    assert expansion["n_instances_dtype"] == sum(expansion["per_format"].values())
    assert expansion["n_instances"] > expansion["n_instances_dtype"]
    assert expansion["n_grid_families"] == 23
    # Estimate from the Phase 12 order is never treated as a count.
    blob = json.dumps(expansion["per_format"])
    assert "21600" not in blob
    fp8 = expand_format("fp8_e4m3", catalog=catalog)
    fp16 = expand_format("fp16", catalog=catalog)
    posit = expand_format("posit8", catalog=catalog)
    lns = expand_format("lns16", catalog=catalog)
    int8 = expand_format("int8", catalog=catalog)
    mxfp4 = expand_format("mxfp4", catalog=catalog)
    gptq = expand_format("gptq", catalog=catalog)
    assert fp8["n"] > 0 and fp16["n"] > 0
    assert fp8["home"] is True
    home_modes = {q["mode"] for q in fp8["questions"] if q["tag"] == "HOME"}
    assert home_modes == {"format-only"}
    assert all(q["tag"] != "HOME" for q in fp16["questions"])
    assert posit["accuracy_only"] is True
    assert lns["accuracy_only"] is True
    assert all(q["family"] in (
        "FMT", "ERR", "ACCUM", "EDGE", "CALIB", "DETERM", "INPUT", "MIXED")
        for q in posit["questions"])
    assert any(q["mode"] == "adapt" and q.get("adaptation_note")
               for q in fp16["questions"])
    assert any(q["mode"] == "adapt" for q in int8["questions"])
    assert mxfp4["n"] > 0
    assert gptq["gemm"] is False
    for payload in (fp8, fp16, posit, int8):
        for row in payload["questions"]:
            assert row["verification"] == "UNVERIFIED"
            assert row["status"] == "QUEUED"
            assert row["status"] != "BLOCKED"


def test_fp8_blocked_rows_get_path_or_wall():
    resolved = resolve_fp8_blocked(root=ROOT)
    assert resolved["n_blocked"] == 183
    assert resolved["n_resolved"] == 183
    assert resolved["n_path"] + resolved["n_wall"] == 183
    for row in resolved["rows"]:
        assert row["former_status"] == "BLOCKED"
        assert row["status"] != "BLOCKED"
        assert row["verification"] == "UNVERIFIED"
        if row["result"] == "wall":
            assert row["wall_reason"]
            assert row["run_path"] is None
        else:
            assert row["run_path"] in ("native", "built", "emulated")
    ledger = build_ledger("fp8_e4m3")
    assert ledger["n"] == expand_format("fp8_e4m3")["n"]
    assert all(r["status"] in LEDGER_STATUSES for r in ledger["rows"])
    assert all(r["status"] != "BLOCKED" for r in ledger["rows"])
    blocked_ids = {r["id"] for r in resolved["rows"]}
    ledger_blocked = [r for r in ledger["rows"] if r["id"] in blocked_ids]
    assert len(ledger_blocked) == len(
        [r for r in ledger["rows"] if r["id"] in blocked_ids])
    for row in ledger_blocked:
        assert row["result"] == "wall" or row["run_path"] in (
            "native", "built", "emulated")
        assert row["verification"] == "UNVERIFIED"


def test_other_format_ledger_is_unverified_queued():
    ledger = build_ledger("fp16")
    assert ledger["n"] > 0
    assert ledger["verification"] == "UNVERIFIED"
    for row in ledger["rows"]:
        assert row["status"] == "QUEUED"
        assert row["verification"] == "UNVERIFIED"
        assert row["status"] != "BLOCKED"
        assert "BLOCKED" not in row["status"]


def test_gemm_filter_removes_nongemm_cells():
    registry = dtype_registry.load_registry()
    filt = gemm_filter_report(registry)
    assert filt["cells_before"] == 10976
    assert filt["cells_removed"] > 0
    assert "power_state_hold" in filt["nongemm_types"]
    assert "rotation_incoherence" in filt["nongemm_types"]
    cells = bs.planned_catalog()
    formats = {c["format"] for c in cells}
    assert "power_state_hold" not in formats
    assert "rotation_incoherence" not in formats
    assert len(cells) == filt["cells_after"]
    for entry in registry["types"]:
        if entry["name"] in ("power_state_hold", "rotation_incoherence"):
            assert is_gemm_type(entry) is False


def test_question_axis_cells_match_expander():
    catalog = load_catalog(root=ROOT)
    expansion = expand_all(catalog=catalog)
    cells = question_cells(catalog=catalog)
    assert len(cells) == expansion["n_instances_dtype"]
    ids = [c["id"] for c in cells]
    assert len(ids) == len(set(ids))
    assert all(c.get("axis") == "question" for c in cells)
    assert all(c.get("verification") == "UNVERIFIED" for c in cells)


def test_scheduler_plan_only_prints_question_axis(tmp_path, capsys, monkeypatch):
    fixture_root = _fixture_root(tmp_path)
    monkeypatch.setenv("ANYCHIP_ROOT", str(fixture_root))
    out = tmp_path / "q-plan"
    rc = bs.main([
        "--dry-run", "--catalog", "questions", "--plan-only",
        "--out", str(out),
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "question axis" in captured
    assert "per-format counts (from the expander)" in captured
    assert "fp16:" in captured
    assert "FIXTURE DATA" in captured
    assert "21600" not in captured
    axis = json.loads((out / "question-axis.json").read_text(encoding="utf-8"))
    expansion = expand_all(catalog=load_catalog(root=fixture_root))
    assert axis["n_cells"] == expansion["n_instances_dtype"]
    assert axis["per_format"]["fp16"] == expansion["per_format"]["fp16"]
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    assert plan["n_cells"] == expansion["n_instances_dtype"]
    assert plan["catalog"] == "questions"


def test_scheduler_planned_filter_reported(tmp_path, capsys):
    out = tmp_path / "gemm-plan"
    rc = bs.main([
        "--dry-run", "--catalog", "planned", "--plan-only",
        "--out", str(out),
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    filt = bs.planned_catalog_filter_report()
    assert f"removed {filt['cells_removed']} cells" in captured
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    assert plan["n_cells"] == filt["cells_after"]


def test_scheduler_device_class_system_question_axis(tmp_path, capsys):
    rc = bs.main([
        "--dry-run", "--catalog", "questions", "--plan-only",
        "--device", "gpu0", "--fixtures", str(FIX),
        "--out", str(tmp_path / "gpu0"),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "question axis" in out
    plan = json.loads(
        (tmp_path / "gpu0" / "device-plan.json").read_text(encoding="utf-8"))
    axis = plan["question_axis"]
    assert axis["n_cells"] > 0
    gpu_formats = set(axis["devices"][0]["per_format"])
    assert "fp16" in gpu_formats
    assert "avx512_fp16_vector" not in gpu_formats

    rc = bs.main([
        "--dry-run", "--catalog", "questions", "--plan-only",
        "--device", "cpu", "--fixtures", str(FIX),
        "--out", str(tmp_path / "cpu"),
    ])
    assert rc == 0
    cpu_plan = json.loads(
        (tmp_path / "cpu" / "device-plan.json").read_text(encoding="utf-8"))
    cpu_formats = set(cpu_plan["question_axis"]["devices"][0]["per_format"])
    assert "fp16" in cpu_formats  # domain both
    assert "fp8_e4m3" not in cpu_formats  # gpu-only
    assert "avx512_fp16_vector" in cpu_formats

    rc = bs.main([
        "--dry-run", "--catalog", "questions", "--plan-only",
        "--system", "--fixtures", str(FIX),
        "--out", str(tmp_path / "sys"),
    ])
    assert rc == 0
    sys_plan = json.loads(
        (tmp_path / "sys" / "device-plan.json").read_text(encoding="utf-8"))
    assert sys_plan["n_devices"] == 4
    assert sys_plan["question_axis"]["n_cells"] > 0


def test_cli_questions_expand_list_stats(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ANYCHIP_ROOT", str(_fixture_root(tmp_path)))
    rc = anychip_cli.main(["questions", "stats"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "FIXTURE DATA" in out
    assert "per-format counts (from the expander)" in out
    assert "fp16:" in out
    assert "21600" not in out
    rc = anychip_cli.main(["questions", "expand", "--format", "bf16"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "format: bf16" in out
    rc = anychip_cli.main(["questions", "list", "--format", "int8", "--limit", "5"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "FIXTURE DATA" in out
    assert "int8" in out


def test_cli_questions_stats_real_catalog_when_present(capsys):
    if not _real_catalog_present():
        return
    rc = anychip_cli.main(["questions", "stats"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "FIXTURE DATA" not in out
    assert "DERIVED" in out or "committed catalog" in out
    assert "fp16:" in out


def test_report_cards_include_question_coverage(tmp_path):
    report = report_card.build_report(
        "gfx1201", root=ROOT, fixtures=str(REPORT_FIX))
    section = report["question_coverage"]
    assert section["answered"] == 0
    assert section["verdict"] == "UNVERIFIED"
    assert section["asked"] > 0
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert "## Question coverage" in md
    assert "UNVERIFIED" in md
    assert "Question coverage" in html
    assert "21600" not in md
    cpu = report_card.build_report(
        "9900x3d", root=ROOT, fixtures=str(REPORT_FIX))
    cpu_formats = {r["format"] for r in cpu["question_coverage"]["rows"]}
    assert "avx512_fp16_vector" in cpu_formats
    assert "fp8_e4m3" not in cpu_formats

    rc = anychip_cli.main([
        "report", "--system", "--inventory-fixtures", str(FIX),
        "--out", str(tmp_path),
    ])
    assert rc == 0
    system = (tmp_path / "system.md").read_text(encoding="utf-8")
    assert "Question coverage" in system
    device_cards = list(tmp_path.glob("pci-*.md")) + list(tmp_path.glob("cpu-*.md"))
    assert device_cards
    text = device_cards[0].read_text(encoding="utf-8")
    assert "Question coverage" in text


def test_module_cli_questions_stats():
    proc = subprocess.run(
        [sys.executable, "-m", "questions", "stats", "--format", "fp32"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "format: fp32" in proc.stdout
    assert "UNVERIFIED" in proc.stdout


def test_counting_basis_untouched_on_inventory_cards(tmp_path):
    rc = anychip_cli.main([
        "inventory", "--fixtures", str(FIX), "--cards",
        "--out", str(tmp_path),
    ])
    assert rc == 0
    payload = json.loads((tmp_path / "inventory.json").read_text(encoding="utf-8"))
    for dev in payload["devices"]:
        assert dev.get("counting_basis")
        assert "tops_v1" in dev["counting_basis"]
    system = json.loads((tmp_path / "system.json").read_text(encoding="utf-8"))
    assert "tops_v1" in (system.get("counting_basis") or "")
