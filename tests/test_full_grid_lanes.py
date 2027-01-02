"""Every lane must accept the full processor x format x input-set grid."""
from __future__ import annotations

import ast
from pathlib import Path

from live_battery.grid import BACKENDS, INPUT_SETS, PROCESSORS, plan_grid, registry_formats
from live_battery.lanes import LANES, lane_axis_values, program_lanes
from live_battery.soak import run_cell

ROOT = Path(__file__).resolve().parent.parent
LANE_FILES = (
    ROOT / "live_battery" / "soak.py",
    ROOT / "live_battery" / "cpu_lane.py",
    ROOT / "live_battery" / "igpu_lane.py",
    ROOT / "live_battery" / "lanes.py",
)


def test_every_lane_declares_the_full_grid_axes():
    processors = {item["id"] for item in PROCESSORS}
    formats = set(registry_formats())
    inputs = set(INPUT_SETS)
    assert {lane["name"] for lane in LANES} == set(BACKENDS)
    for lane in LANES:
        assert set(lane_axis_values(lane, "processors")) == processors, lane["name"]
        assert set(lane_axis_values(lane, "formats")) == formats, lane["name"]
        assert set(lane_axis_values(lane, "input_sets")) == inputs, lane["name"]
        assert lane["backends"], lane["name"]
    programs = program_lanes()
    assert programs
    for lane in programs:
        assert set(lane_axis_values(lane, "processors")) == processors, lane["name"]
        assert set(lane_axis_values(lane, "formats")) == formats, lane["name"]
        assert set(lane_axis_values(lane, "input_sets")) == inputs, lane["name"]
        assert set(lane_axis_values(lane, "backends")) == set(BACKENDS), lane["name"]


def test_lane_sources_do_not_hardwire_a_narrow_dtype_or_device_list():
    grid_formats = set(registry_formats())
    grid_processors = {item["id"] for item in PROCESSORS}
    watched = {"FORMATS", "PROCESSORS", "DEVICES", "DTYPES", "INPUT_SETS"}
    for path in LANE_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if not watched.intersection(names):
                continue
            if not isinstance(node.value, (ast.Tuple, ast.List)):
                continue
            values = [
                elt.value for elt in node.value.elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            ]
            value_set = set(values)
            if names[0] in ("FORMATS", "DTYPES") and value_set and value_set != grid_formats:
                raise AssertionError(
                    f"{path.name} declares a format list narrower than the grid: {sorted(value_set)}")
            if names[0] in ("PROCESSORS", "DEVICES") and value_set and value_set != grid_processors:
                raise AssertionError(
                    f"{path.name} declares a processor list narrower than the grid: {sorted(value_set)}")
    soak = (ROOT / "live_battery" / "soak.py").read_text(encoding="utf-8")
    assert '("fp16", "fp32", "bf16", "fp64", "int8", "fp8_e4m3", "fp8_e5m2")' not in soak


def test_soak_logs_a_reason_for_every_planned_combination():
    cells = plan_grid(
        formats=["fp16", "fp8_e4m3"],
        input_sets=["normal", "zeros"],
        backends=["torch", "torch-cpu"],
        cpu_flag_text="flags :\n",
    )
    assert len(cells) == 4 * 2 * 2 * 2
    for cell in cells:
        outcome = run_cell(cell, runner=None)
        status = outcome.get("coverage_status") or outcome.get("status")
        assert status in (
            "measured", "emulated", "needs-emulation", "needs-executor",
            "not-applicable", "impossible", "wall", "noise", "suspect",
        ), outcome
        if status not in ("measured", "emulated"):
            assert outcome.get("wall_reason"), outcome


def test_every_joe_program_is_queued_across_the_grid():
    from live_battery.lanes import program_names
    from live_battery.soak import program_cells
    names = program_names()
    assert len(names) == 33
    cells = program_cells(
        formats=["fp16", "fp8_e4m3"],
        processors=None,
        cpu_flag_text="flags :\n",
    )
    # 33 programs x 4 processors x 2 formats x 9 input sets x 12 backends
    assert len(cells) == 33 * 4 * 2 * 9 * 12
    by_program = {}
    for cell in cells:
        by_program.setdefault(cell["program"], set()).add(
            (cell["processor"], cell["format"], cell["input_set"], cell["backend"]))
    assert set(by_program) == set(names)
    expected = {
        (processor["id"], fmt, inputs, backend)
        for processor in PROCESSORS
        for fmt in ("fp16", "fp8_e4m3")
        for inputs in INPUT_SETS
        for backend in BACKENDS
    }
    for name, combos in by_program.items():
        assert combos == expected, name
    sample = next(
        cell for cell in cells
        if cell["program"] == "BLAS pick (top5pick)" and cell["planned_status"] != "not-applicable"
    )
    outcome = run_cell(sample, runner=None)
    assert outcome["coverage_status"] == "needs-executor"
    assert outcome.get("wall_reason")
    assert sample["processor"] in outcome["wall_reason"]
    assert sample["backend"] in outcome["wall_reason"]


def test_census_program_and_non_compute_program_return_specific_outcomes():
    from live_battery.soak import program_cells
    cells = program_cells(
        formats=["fp8_e4m3"],
        processors=[{"id": "gfx1010", "class": "dgpu", "name": "RX 5700 XT", "vendor": "amd"}],
        cpu_flag_text="flags :\n",
    )
    census = next(
        cell for cell in cells
        if cell["program"] == "Census and layouts (battery torch lane)"
        and cell["backend"] == "torch" and cell["input_set"] == "normal"
    )
    outcome = run_cell(census, runner=None)
    assert outcome["coverage_status"] in ("measured", "emulated", "impossible")
    assert outcome.get("wall_reason") or outcome["coverage_status"] in ("measured", "emulated")
    if outcome["coverage_status"] == "impossible":
        assert outcome["wall_reason"]
        assert "gfx1010" in outcome["wall_reason"] or "fp8" in outcome["wall_reason"]
    helper = next(
        cell for cell in cells
        if cell["program"] == "AnyChip harvest" and cell["backend"] == "torch"
        and cell["input_set"] == "normal"
    )
    blocked = run_cell(helper, runner=None)
    assert blocked["coverage_status"] == "impossible"
    assert "harvest" in blocked["wall_reason"]
    assert "gfx1010" in blocked["wall_reason"]
