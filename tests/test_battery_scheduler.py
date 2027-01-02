"""CPU tests for battery_scheduler.py.

Covers the approved staged order, the pilot cost-model ETA, sentinel
drift flagging, seeded shuffle reproducibility, and resume. Dry-run
only: no GPU, no fabricated measurements.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import battery_scheduler as bs


def _model_unit():
    return {
        "pilot_size": bs.PILOT_SIZE,
        "families": {f: {"median_pilot_s": 1.0, "n": 1,
                         "min_pilot_s": 1.0, "max_pilot_s": 1.0}
                     for f in list(bs.PROBE_FAMILIES) + ["sentinel"]},
    }


def test_planned_catalog_is_registry_times_families():
    cells = bs.planned_catalog()
    registry = bs.dtype_registry.load_registry()
    filt = bs.planned_catalog_filter_report(registry)
    unfiltered = (len(registry["types"]) * len(bs.PROBE_FAMILIES)
                  * len(bs.DEFAULT_SIZES) * len(bs.DEFAULT_LAYOUTS))
    assert unfiltered == 10976
    assert filt["cells_before"] == unfiltered
    assert filt["cells_removed"] > 0
    assert len(cells) == filt["cells_after"]
    assert len(cells) == unfiltered - filt["cells_removed"] - filt["layout_duplicates_removed"]
    ids = [c["id"] for c in cells]
    assert len(ids) == len(set(ids))
    formats = {c["format"] for c in cells}
    assert "power_state_hold" not in formats
    assert "rotation_incoherence" not in formats
    assert all("run_path" not in c or c.get("run_path") in bs.RUN_PATHS
               for c in cells)


def test_every_format_gets_a_run_path_never_blocked():
    cells = bs.fake_catalog()
    census = bs.fake_census(cells)
    for cell in cells:
        path = bs.assign_run_path(cell["format"], census)
        assert path in bs.RUN_PATHS
        assert path != "blocked"
        assert path != "BLOCKED"
    # Unmeasured format still gets the emulation floor.
    empty = {"formats": {}}
    assert bs.assign_run_path("not_a_real_format", empty) == "emulated"


def test_stage2_prefers_high_value_per_time_and_stage3_is_deep_tail():
    cells = bs.fake_catalog()
    model = _model_unit()
    plan = bs.plan_battery(cells, seed=7, cost_model=model)
    stage2_ids = [c["id"] for c in plan["stage2"]]
    stage3_ids = [c["id"] for c in plan["stage3"]]
    assert stage2_ids and stage3_ids
    assert set(stage2_ids).isdisjoint(stage3_ids)
    assert set(stage2_ids) | set(stage3_ids) == {c["id"] for c in cells}
    # Deep cells are the stage-3 tail.
    assert all(c["depth"] == "deep" for c in plan["stage3"])
    assert all(c["depth"] != "deep" for c in plan["stage2"])
    # An FP4 / anomaly / INT4 cell should appear in stage 2 (none of the
    # high-value fake cells that are shallow should be deferred).
    shallow_high = [c for c in cells
                    if c["depth"] != "deep" and (
                        "dz4_fp4" in c["value_tags"]
                        or "anomaly" in c["value_tags"]
                        or "substrate" in c["value_tags"])]
    assert shallow_high
    for cell in shallow_high:
        assert cell["id"] in stage2_ids
    vpt = []
    for cell in plan["stage2"]:
        pred = bs.predict_cell_s(cell, model)
        vpt.append(bs.value_score(cell) / pred)
    # The maximum value-per-time cell is in the first half of stage 2.
    best = max(range(len(vpt)), key=lambda i: vpt[i])
    assert best < max(1, len(vpt) // 2 + 2)


def test_seeded_shuffle_is_reproducible_and_seed_changes_order():
    cells = bs.fake_catalog()
    a, groups_a = bs.shuffle_groups(cells, seed=42)
    b, groups_b = bs.shuffle_groups(cells, seed=42)
    c, _ = bs.shuffle_groups(cells, seed=99)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    assert groups_a == groups_b
    assert [x["id"] for x in a] != [x["id"] for x in c]
    # Same members, only order inside groups changes.
    assert sorted(x["id"] for x in a) == sorted(x["id"] for x in cells)


def test_pilot_cost_model_and_eta(tmp_path):
    out = tmp_path / "eta-run"
    summary = bs.run_battery(out_dir=str(out), dry_run=True, catalog="fake",
                             seed=3, sentinel_every=100, job_id="eta-job")
    model = summary["model"]
    assert model["families"]
    for family, info in model["families"].items():
        assert info["n"] >= 1
        assert info["median_pilot_s"] > 0
    eta = json.loads((out / "eta.json").read_text())
    assert eta["eta_seconds"] > 0
    assert eta["cells"] == summary["n_cells"]
    # Predicted full-run time scales with size * reps versus the pilot.
    cell = next(c for c in bs.fake_catalog() if c["size"] == 2048)
    pilot_t = bs.predict_cell_s(cell, model, size=cell["pilot_size"],
                                reps=cell["pilot_reps"])
    full_t = bs.predict_cell_s(cell, model)
    assert full_t > pilot_t
    expected_scale = (
        (cell["size"] / cell["pilot_size"])
        * (cell["full_reps"] / cell["pilot_reps"])
    )
    assert abs(full_t / pilot_t - expected_scale) < 1e-9


def test_sentinel_drift_flags_later_results(tmp_path):
    out = tmp_path / "drift-run"
    runner = bs.FakeRunner(sentinel_metric=1.0, drift_after=4, drift_metric=2.0)
    summary = bs.run_battery(
        out_dir=str(out), dry_run=True, catalog="fake", seed=1,
        sentinel_every=3, drift_threshold=0.15, runner=runner,
        job_id="drift-job")
    rows = [json.loads(line) for line in
            (out / "results.jsonl").read_text().splitlines() if line]
    checks = [r for r in rows if r.get("kind") == "sentinel_check"]
    assert checks
    assert any(c.get("drift") for c in checks)
    flagged = [r for r in rows if r.get("kind") == "cell" and r.get("drift_flagged")]
    assert flagged
    assert summary["drift_flagged"] == len(flagged)
    # A result written before any drift stays unflagged.
    cells = [r for r in rows if r.get("kind") == "cell"]
    assert cells[0]["drift_flagged"] is False


def test_resume_skips_finished_cells(tmp_path):
    out = tmp_path / "resume-run"
    first = bs.run_battery(
        out_dir=str(out), dry_run=True, catalog="fake", seed=5,
        sentinel_every=100, stop_after=4, job_id="resume-job")
    assert first["stopped"] is True
    rows1 = [json.loads(line) for line in
             (out / "results.jsonl").read_text().splitlines() if line]
    finished_cells = [(r["stage"], r["cell_id"]) for r in rows1
                      if r.get("kind") == "cell"]
    assert len(finished_cells) == 4
    second = bs.run_battery(
        out_dir=str(out), dry_run=True, catalog="fake", seed=5,
        sentinel_every=100, resume=True, job_id="resume-job")
    assert second["stopped"] is False
    rows2 = [json.loads(line) for line in
             (out / "results.jsonl").read_text().splitlines() if line]
    cell_keys = [(r["stage"], r["cell_id"]) for r in rows2 if r.get("kind") == "cell"]
    # No finished cell is rewritten.
    assert cell_keys[:4] == finished_cells
    assert len(cell_keys) == len(set(cell_keys))
    # Full catalog covered at stage 1 plus the full-run stage for each cell.
    fake_ids = {c["id"] for c in bs.fake_catalog()}
    stage1 = {cid for stage, cid in cell_keys if stage == 1}
    later = {cid for stage, cid in cell_keys if stage in (2, 3)}
    assert stage1 == fake_ids
    assert later == fake_ids


def test_results_carry_boundary_fields_and_legal_status(tmp_path):
    out = tmp_path / "bound-run"
    runner = bs.FakeRunner(walls={"posit8/floor_ceiling_census/64/NN"})
    bs.run_battery(out_dir=str(out), dry_run=True, catalog="fake", seed=2,
                   sentinel_every=100, runner=runner, job_id="bound-job")
    rows = [json.loads(line) for line in
            (out / "results.jsonl").read_text().splitlines() if line]
    cells = [r for r in rows if r.get("kind") == "cell"]
    assert cells
    for row in cells:
        assert row["status"] in bs.RESULT_STATUSES
        assert row["status"] != "BLOCKED"
        b = row["boundary"]
        for key in ("device", "rocm", "driver", "clang", "shape", "layout",
                    "accumulator", "date", "job_id"):
            assert key in b
        assert b["job_id"] == "bound-job"
        assert row["run_path"] in bs.RUN_PATHS
    walls = [r for r in cells if r["status"] == "wall"]
    assert walls
    assert walls[0]["wall_reason"]


def test_dry_run_cli(tmp_path):
    out = tmp_path / "cli-run"
    rc = bs.main(["--dry-run", "--out", str(out), "--seed", "11",
                  "--sentinel-every", "50", "--job-id", "cli-job"])
    assert rc == 0
    assert (out / "results.jsonl").exists()
    assert (out / "eta.json").exists()
    assert (out / "stage0.json").exists()
    stage0 = json.loads((out / "stage0.json").read_text())
    assert "validity" in stage0 and "census" in stage0
    assert stage0["census"]["policy"].startswith("BLOCKED is not a status")


def test_group_key_is_configurable():
    cell = bs.fake_catalog()[0]
    assert bs.group_key(cell, ("format",)) == f"format={cell['format']}"
    assert "checkpoint=" in bs.group_key(cell, ("checkpoint", "kernel"))
