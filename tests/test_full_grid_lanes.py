"""Every lane must accept the full processor x format x input-set grid."""
from __future__ import annotations

import ast
from pathlib import Path

from live_battery.grid import BACKENDS, INPUT_SETS, PROCESSORS, plan_grid, registry_formats
from live_battery.lanes import LANES, lane_axis_values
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
            "not-applicable", "wall", "noise", "suspect",
        ), outcome
        if status not in ("measured", "emulated"):
            assert outcome.get("wall_reason"), outcome
