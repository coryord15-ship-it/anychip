"""CPU and iGPU lanes. No owner GPU required."""
from __future__ import annotations

import os
from pathlib import Path

from live_battery.cpu_lane import (
    MIN_REP_S,
    MIN_REPS,
    SWEEP_SIZES,
    WARMUP_ITERS,
    available_backends,
    ccd_cpus,
    measure_size,
    pin_ccd,
    pin_cell,
    run_cpu_gemm,
    sweep_sizes,
    x3d_ccd_cpus,
)
from live_battery.igpu_lane import find_igpu, run_igpu_gemm
from live_battery.soak import run_cell


def test_cpu_lane_records_missing_backend_as_wall():
    out = run_cpu_gemm("fp32", backend="aocl-blis")
    assert out["status"] == "wall"
    assert "not present" in out["wall_reason"]
    assert out["device_run"] is False


def test_measure_size_uses_warmups_reps_and_a_50ms_floor():
    calls = {"n": 0}
    clock = {"t": 0.0}

    def gemm():
        calls["n"] += 1
        clock["t"] += 0.01

    def now():
        return clock["t"]

    timed = measure_size(gemm, clock=now)
    assert timed["warmup"] >= WARMUP_ITERS
    assert timed["reps"] >= MIN_REPS
    assert timed["inner_iters"] >= 5
    assert timed["elapsed_s"] >= MIN_REP_S
    assert timed["under_floor"] is False
    assert calls["n"] >= WARMUP_ITERS + MIN_REPS


def test_rep_under_the_floor_is_noise_not_measured():
    clock = {"t": 0.0}

    def gemm():
        clock["t"] += 1e-9

    timed = measure_size(gemm, clock=lambda: clock["t"], floor_s=MIN_REP_S)
    assert timed["under_floor"] is True
    assert timed["inner_iters"] == 1 << 16


def test_cpu_sweep_includes_the_required_sizes():
    assert sweep_sizes(ram_bytes=1024) == SWEEP_SIZES
    assert 8192 in sweep_sizes(ram_bytes=64 * 1024 ** 3)
    assert SWEEP_SIZES == (256, 1024, 2048, 4096)


def test_under_floor_cell_is_not_measured(monkeypatch):
    def fake_measure(gemm, **kwargs):
        return {
            "inner_iters": 1,
            "warmup": 3,
            "reps": 5,
            "elapsed_reps_s": [0.001] * 5,
            "elapsed_s": 0.001,
            "per_op_s": 0.001,
            "under_floor": True,
        }

    monkeypatch.setattr("live_battery.cpu_lane.measure_size", fake_measure)
    monkeypatch.setattr("live_battery.cpu_lane._gemm_fn", lambda backend, size: (lambda: None))
    monkeypatch.setattr("live_battery.cpu_lane.available_backends", lambda: ["numpy-openblas"])
    out = run_cpu_gemm("fp32", size=256, backend="numpy-openblas")
    assert out["coverage_status"] == "noise"
    assert out["status"] == "noise"
    assert out["device_run"] is False
    assert out["metric"] is None


def test_numpy_or_torch_cpu_lane_records_discipline_when_present():
    backends = available_backends()
    if "numpy-openblas" in backends:
        backend = "numpy-openblas"
    elif "torch-cpu" in backends:
        backend = "torch-cpu"
    else:
        out = run_cpu_gemm("fp32", size=8, backend="numpy-openblas")
        assert out["status"] == "wall"
        assert out["device_run"] is False
        return
    out = run_cpu_gemm("fp32", size=256, backend=backend)
    assert out["sweep"] == [256]
    assert out["sizes"][0]["warmup"] >= 3
    assert out["sizes"][0]["reps"] >= 5
    assert "threads" in out
    assert "blas" in out
    assert set(out["isa"]) == {"avx512", "vnni", "bf16"}
    assert "cpu_clock_mhz" in out
    if out["sizes"][0]["under_floor"]:
        assert out["coverage_status"] in ("noise", "suspect")
        assert out["device_run"] is False
    else:
        assert out["coverage_status"] == "measured"
        assert out["metric"] is not None


def test_ccd_pin_is_per_cell_and_affinity_is_restored(tmp_path):
    root = _fake_ccd_sysfs(tmp_path)
    assert ccd_cpus("cache", root) == [0, 1]
    assert ccd_cpus("frequency", root) == [2, 3]
    skipped = pin_ccd(False)
    assert skipped["pinned"] is False
    assert isinstance(x3d_ccd_cpus("/no/such/cpu"), list)
    if not hasattr(os, "sched_getaffinity"):
        return
    before = set(os.sched_getaffinity(0))
    with pin_cell("cache", sys_root=str(root)) as record:
        assert record["ccd"] == "cache"
        assert record["cpus"] == [0, 1]
    assert set(os.sched_getaffinity(0)) == before


def _fake_ccd_sysfs(tmp_path):
    root = Path(tmp_path) / "cpu"
    for cpu, shared, size in (
        (0, "0-1", "96M"),
        (1, "0-1", "96M"),
        (2, "2-3", "32M"),
        (3, "2-3", "32M"),
    ):
        cache = root / f"cpu{cpu}" / "cache" / "index3"
        cache.mkdir(parents=True)
        (cache / "size").write_text(size + "\n", encoding="utf-8")
        (cache / "shared_cpu_list").write_text(shared + "\n", encoding="utf-8")
    return root


def test_igpu_lane_walls_when_gfx1036_is_absent():
    index, reason = find_igpu(None)
    assert index is None
    assert "torch" in reason
    out = run_igpu_gemm(None)
    assert out["status"] == "wall"
    assert out["device_run"] is False
    assert "gfx1036" in out["wall_reason"] or "torch" in out["wall_reason"]


def test_soak_runs_cpu_cell_instead_of_leaving_it_planned(monkeypatch):
    seen = {}

    def fake_gemm(fmt, backend=None, pin=False, ccd="cache", **kwargs):
        seen["fmt"] = fmt
        seen["backend"] = backend
        seen["pin"] = pin
        seen["ccd"] = ccd
        return {
            "status": "ok",
            "coverage_status": "measured",
            "metric": 1.0,
            "device_run": True,
            "wall_reason": None,
            "sweep": [256, 1024, 2048, 4096],
        }

    monkeypatch.setattr("live_battery.cpu_lane.run_cpu_gemm", fake_gemm)
    cell = {
        "id": "cpu-9900x3d/fp32/normal/numpy-openblas",
        "kind": "grid",
        "processor": "cpu-9900x3d",
        "format": "fp32",
        "backend": "numpy-openblas",
        "planned_status": "needs-executor",
    }
    out = run_cell(cell)
    assert out["cell_id"] == cell["id"]
    assert out["coverage_status"] == "measured"
    assert seen["backend"] == "numpy-openblas"
    assert out["sweep"] == [256, 1024, 2048, 4096]
