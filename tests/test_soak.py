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
    assert first["covered"] == 0
    assert first["status_counts"]["needs-executor"] + first["status_counts"]["not-applicable"] == 5
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert len(state["done"]) == 5
    second = soak_cycle(out, grid, max_cells=5, cycle=1)
    assert second["covered"] == 0
    assert sum(second["status_counts"].values()) == 10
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
    assert report["covered"] == 0
    assert report["percent"] == 0.0
    assert report["status_counts"]["needs-executor"] == 1
    assert report["by_axis"]["processor"]["gfx1201"]["percent"] == 0.0


def test_format_spec_is_computed_per_format_not_measured():
    from live_battery.executors import format_code_census, run_question

    e4 = format_code_census("fp8_e4m3")
    e5 = format_code_census("fp8_e5m2")
    assert e4["finite"] != e5["finite"]
    assert e4["nan"] == 2
    assert e5["inf"] == 2
    question = {
        "id": "0001",
        "tag": "HOME",
        "text": "e4m3 and e5m2 code census",
        "applicability": {"fp8_e4m3": "format-only", "fp8_e5m2": "format-only"},
    }
    out = run_question(question)
    assert out["coverage_status"] == "computed"
    assert out["status"] == "computed"
    assert out["device_run"] is False
    assert out["run_path"] != "native"
    finites = {row["format"]: row["finite"] for row in out["computed"]}
    assert finites["fp8_e4m3"] == e4["finite"]
    assert finites["fp8_e5m2"] == e5["finite"]


def test_two_questions_cannot_share_a_measured_cell_or_constant():
    from live_battery.executors import run_question

    class Runner:
        def __init__(self):
            self.ids = []

        def run(self, cell, size, reps, stage):
            self.ids.append(cell["id"])
            return {
                "status": "ok",
                "run_path": "native",
                "metric": float(size),
                "verified": False,
            }

    runner = Runner()
    questions = [
        {
            "id": "0100",
            "tag": "CORE",
            "text": "fp16 NN GEMM at 2048^3 with normal inputs",
            "applicability": {"fp16": "as-is"},
        },
        {
            "id": "0101",
            "tag": "CORE",
            "text": "fp16 TN GEMM at 1024^3 with normal inputs",
            "applicability": {"fp16": "as-is"},
        },
        {
            "id": "0102",
            "tag": "ROLE",
            "text": "Does this role question name no shape?",
            "applicability": {"fp16": "as-is"},
        },
    ]
    rows = [run_question(question, runner=runner) for question in questions]
    measured = [row for row in rows if row.get("coverage_status") == "measured"]
    assert len(measured) == 2
    cell_ids = [row["device_cell_id"] for row in measured]
    assert len(set(cell_ids)) == len(cell_ids)
    assert all(row.get("device_run") for row in measured)
    assert rows[2]["coverage_status"] == "needs-executor"
    constants = [
        row for row in rows
        if row.get("coverage_status") == "measured" and not row.get("device_run")
    ]
    assert constants == []


def test_require_no_needs_executor_flag_is_declared():
    import inspect
    from live_battery.soak import main
    source = inspect.getsource(main)
    assert "--require-no-needs-executor" in source


def test_default_soak_out_is_outside_the_repo():
    import subprocess
    from live_battery.soak import main
    import inspect
    source = inspect.getsource(main)
    assert ".anychip" in source
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "results/soak"],
        cwd=ROOT,
    )
    assert ignored.returncode == 0
    default = Path.home() / ".anychip" / "soak"
    assert ROOT not in default.parents and default != ROOT
