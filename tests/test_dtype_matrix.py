"""Phase 13 dtype-matrix families. FIXTURE DATA only; no invented measurements."""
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
from dtype_matrix.applicability import family_applies  # noqa: E402
from dtype_matrix.families import FAMILIES, MATRIX_FAMILIES  # noqa: E402
from dtype_matrix.harness import load_fixture, run_harness  # noqa: E402
from dtype_matrix.isa import family_isa_decision  # noqa: E402
from dtype_matrix.scheduler import cell_counts, dtype_matrix_cells, filter_report  # noqa: E402
from dtype_matrix.strix_halo import build_model  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "inventory" / "owner-rig.json"
REPORT_FIX = ROOT / "tests" / "fixtures" / "adapters" / "owner-roster.json"


def test_twenty_three_matrix_families_plus_extras():
    assert len(MATRIX_FAMILIES) == 23
    assert "batch_invariance" in FAMILIES
    assert "data_dependent_timing" in FAMILIES
    assert "strix_halo_roofline" in FAMILIES
    assert len(FAMILIES) == 26


def test_every_family_registered_and_filter_walks_98_types():
    registry = dtype_registry.load_registry()
    assert len(registry["types"]) == 98
    cells = dtype_matrix_cells()
    assert cells
    families = {c["family"] for c in cells}
    assert families == set(FAMILIES)
    ids = [c["id"] for c in cells]
    assert len(ids) == len(set(ids))
    # Non-operand types do not get GEMM-strict cells.
    gemm_fams = {"grouped_gemm_moe", "output_dtype_matrix", "wave_wmma_swmmac"}
    for cell in cells:
        if cell["family"] in gemm_fams:
            assert cell["format"] not in (
                "power_state_hold", "rotation_incoherence")
    filt = filter_report()
    assert filt["cells_removed"] > 0
    assert filt["cells_kept"] == len(cells)
    blob = json.dumps(cells)
    assert "BLOCKED" not in blob
    assert all(c["verification"] == "UNVERIFIED" for c in cells)


def test_phase12_filter_drops_nongemm_for_output_dtype():
    registry = dtype_registry.load_registry()
    by_name = {e["name"]: e for e in registry["types"]}
    mode, _ = family_applies("output_dtype_matrix", by_name["fp16"])
    assert mode
    mode, reason = family_applies("output_dtype_matrix", by_name["power_state_hold"])
    assert mode is None
    assert "GEMM" in reason or "filter" in reason


def test_fixture_harnesses_labelled_and_cpu_testable():
    readme = (ROOT / "tests" / "fixtures" / "dtype_matrix" / "README.md").read_text(
        encoding="utf-8")
    assert "FIXTURE DATA" in readme
    for family in FAMILIES:
        payload = load_fixture(family)
        assert payload["fixture"] is True
        rec = run_harness(family, arch="gfx1201")
        assert rec["verification"] == "UNVERIFIED"
        assert rec["metrics"] == {}
        assert "FIXTURE DATA" in (rec.get("label") or "")
        assert rec["status"] in ("ok", "wall")
        assert rec["status"] != "BLOCKED"
        assert "BLOCKED" not in json.dumps(rec)


def test_gfx1010_isa_walls_and_emulation_stubs():
    wall = family_isa_decision("gfx1010", "wave_wmma_swmmac", "fp16")
    assert wall["isa_wall"] is True
    assert wall["wall_reason"]
    sparse = family_isa_decision("gfx1010", "sparsity_2_4_metadata", "fp16")
    assert sparse["isa_wall"] is True
    fp8 = family_isa_decision("gfx1010", "packed_simd_math", "fp8_e4m3")
    assert fp8["isa_wall"] is False
    assert fp8["run_path"] == "emulated"
    assert fp8["fixpack"]
    rec = run_harness("wave_wmma_swmmac", fmt="fp16", arch="gfx1010")
    assert rec["status"] == "wall"
    assert rec["wall_reason"]


def test_strix_halo_model_live_data_unverified():
    model = build_model()
    assert model["live_data"] == "UNVERIFIED"
    assert model["box_exists"] is False
    assert model["slots"]["bandwidth_cap_gbs"] is None
    assert model["slots"]["live_bandwidth_gbs"] is None
    assert model["metrics"] == {}
    rec = run_harness("strix_halo_roofline")
    assert rec["live_data"] == "UNVERIFIED"


def test_scheduler_dry_run_registers_dtype_matrix(tmp_path):
    import dtype_matrix  # noqa: F401
    rc = bs.main([
        "--dry-run", "--catalog", "dtype-matrix", "--plan-only",
        "--out", str(tmp_path),
    ])
    assert rc == 0
    plan = json.loads((tmp_path / "dtype-matrix-axis.json").read_text(encoding="utf-8"))
    counts = cell_counts()
    assert plan["n_cells"] == counts["n_cells"]
    assert plan["n_cells"] > 0
    assert "fp16" in plan["per_dtype"]
    rc = bs.main([
        "--dry-run", "--catalog", "dtype-matrix",
        "--out", str(tmp_path / "run"), "--seed", "1",
        "--stop-after", "8", "--job-id", "dtype-dry",
    ])
    assert rc == 0
    rc = bs.main([
        "--resume", "--dry-run", "--catalog", "dtype-matrix",
        "--out", str(tmp_path / "run"), "--seed", "1",
        "--stop-after", "4",
    ])
    assert rc == 0


def test_report_cards_include_family_sections(tmp_path):
    report = report_card.build_report(
        "gfx1201", root=ROOT, fixtures=str(REPORT_FIX))
    section = report["dtype_matrix"]
    assert section["verdict"] == "UNVERIFIED"
    assert section["n_families"] == 26
    md = report_card.render_markdown(report)
    html = report_card.render_html(report)
    assert "Phase 13 dtype-matrix" in md
    assert "UNVERIFIED" in md
    assert "Packed SIMD math" in md
    assert "Strix Halo" in md
    assert "Phase 13 dtype-matrix" in html
    rc = anychip_cli.main([
        "report", "--system", "--inventory-fixtures", str(FIX),
        "--out", str(tmp_path),
    ])
    assert rc == 0
    system = (tmp_path / "system.md").read_text(encoding="utf-8")
    assert "Phase 13 dtype-matrix" in system
    device_cards = list(tmp_path.glob("pci-*.md"))
    assert device_cards
    text = device_cards[0].read_text(encoding="utf-8")
    assert "Phase 13 dtype-matrix" in text


def test_cli_stats_and_live_docs(capsys):
    rc = anychip_cli.main(["dtype-matrix", "stats"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "per-family cells:" in out
    assert "packed_simd_math:" in out
    assert "per-dtype cells:" in out
    live = (ROOT / "dtype_matrix" / "LIVE.md").read_text(encoding="utf-8")
    assert "gfx1201" in live
    assert "gfx1010" in live
    assert "RX 9070 XT" in live
    assert "RX 5700 XT" in live


def test_module_cli_stats():
    proc = subprocess.run(
        [sys.executable, "-m", "dtype_matrix", "stats"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "packed_simd_math:" in proc.stdout
