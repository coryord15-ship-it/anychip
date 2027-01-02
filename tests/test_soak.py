"""Soak grid, executors, resume, and coverage. No GPU."""
from __future__ import annotations

import json
from pathlib import Path

from live_battery.executors import TAG_EXECUTORS, executor_for
from live_battery.grid import coverage, plan_grid, uncovered_first
from live_battery.soak import build_queue, soak_cycle
from questions.catalog import load_catalog

ROOT = Path(__file__).resolve().parent.parent


def test_full_grid_plans_every_axis_and_drops_nothing():
    cells = plan_grid(
        formats=["fp16", "amx_tile_int8"],
        input_sets=["normal", "nan-inf"],
        backends=["torch", "torch-cpu"],
        cpu_flag_text="flags : avx512f\n",
    )
    # 4 processors x 2 formats x 2 inputs x 2 backends
    assert len(cells) == 32
    ids = {cell["id"] for cell in cells}
    assert len(ids) == 32
    cpu_amx = [
        cell for cell in cells
        if cell["processor"] == "cpu-9900x3d" and cell["format"] == "amx_tile_int8"
        and cell["backend"] == "torch-cpu"
    ]
    assert cpu_amx
    assert all(cell["planned_status"] == "not-applicable" for cell in cpu_amx)
    gpu_amx = [
        cell for cell in cells
        if cell["processor"] == "gfx1201" and cell["format"] == "amx_tile_int8"
        and cell["backend"] == "torch" and cell["input_set"] == "normal"
    ]
    assert gpu_amx[0]["planned_status"] == "not-applicable"
    assert "CPU ISA" in gpu_amx[0]["reason"]


def test_cpu_amx_is_applicable_when_flags_show_amx():
    cells = plan_grid(
        formats=["amx_tile_int8"],
        input_sets=["normal"],
        backends=["torch-cpu"],
        processors=[{"id": "cpu-9900x3d", "class": "cpu", "vendor": "amd"}],
        cpu_flag_text="flags : amx_tile amx_int8\n",
    )
    assert cells[0]["planned_status"] == "needs-executor"
    assert cells[0]["run_path"] == "native"


def test_every_question_has_an_executor():
    catalog = load_catalog()
    assert catalog["n"] == 2000
    missing = [q["id"] for q in catalog["questions"] if not executor_for(q)]
    assert missing == []
    assert set(TAG_EXECUTORS) == {"CORE", "ROLE", "SCALEQ", "BLOCK", "FLOATSPEC", "HOME"}


def test_soak_resume_skips_done_cells_and_reports_coverage(tmp_path):
    queue = build_queue(
        formats=["fp16"],
        include_questions=False,
        cpu_flag_text="flags :\n",
    )
    # Restrict to the planned grid only; build_queue also adds campaigns.
    grid = [cell for cell in queue if cell["kind"] == "grid"]
    out = tmp_path / "soak"
    first = soak_cycle(out, grid, max_cells=5, cycle=1)
    assert first["covered"] == 5
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert len(state["done"]) == 5
    second = soak_cycle(out, grid, max_cells=5, cycle=1)
    assert second["covered"] == 10
    assert (out / "STATUS.md").is_file()
    assert (out / "heartbeat.json").is_file()
    assert (out / "cycle-0001" / "SUMMARY.md").is_file()
    text = (out / "STATUS.md").read_text(encoding="utf-8")
    assert "Coverage:" in text
    assert "does not post" in text


def test_stop_file_halts_the_cycle(tmp_path):
    queue = [cell for cell in build_queue(formats=["fp32"], include_questions=False)
             if cell["kind"] == "grid"]
    out = tmp_path / "stop"
    out.mkdir()
    (out / "STOP").write_text("stop\n", encoding="utf-8")
    report = soak_cycle(out, queue, cycle=1)
    assert report["covered"] == 0


def test_uncovered_combinations_are_scheduled_first():
    planned = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    order = uncovered_first(planned, {"a"})
    assert [cell["id"] for cell in order] == ["b", "c", "a"]


def test_coverage_percent_and_axis_breakdown():
    planned = plan_grid(
        formats=["fp16"],
        input_sets=["normal"],
        backends=["torch"],
        processors=[{"id": "gfx1201", "class": "dgpu", "vendor": "amd"}],
    )
    report = coverage(planned, [{
        "cell_id": planned[0]["id"],
        "coverage_status": "needs-executor",
    }])
    assert report["planned"] == 1
    assert report["covered"] == 1
    assert report["percent"] == 100.0
    assert report["by_axis"]["processor"]["gfx1201"]["percent"] == 100.0
