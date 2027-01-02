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
    assert timed["per_op_s"] < MIN_REP_S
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
    monkeypatch.setattr("live_battery.cpu_lane._gemm_fn", lambda backend, size, fmt="fp32": (lambda: None))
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
    assert isinstance(out["threads"], dict)
    assert "count" in out["threads"]
    assert "source" in out["threads"]
    assert "threads" not in out["blas"]
    assert set(out["isa"]) == {"avx512", "vnni", "bf16"}
    assert "cpu_clock_mhz" in out
    assert out["sizes"][0]["cpu_clocks"]["cpus"]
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


def test_numpy_blas_config_uses_dicts_and_threads_are_separate(monkeypatch):
    import numpy as np
    from live_battery.cpu_lane import blas_record, numpy_blas_config, thread_count

    cfg = numpy_blas_config()
    assert isinstance(cfg, dict)
    record = blas_record("numpy-openblas")
    assert isinstance(record["numpy_config"], dict)
    assert "threads" not in record

    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.setattr(
        "live_battery.cpu_lane.thread_count", thread_count)
    # Force the env-var path by hiding threadpoolctl.
    import builtins
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "threadpoolctl":
            raise ImportError("threadpoolctl hidden for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    threads = thread_count("numpy-openblas")
    assert threads["count"] == 3
    assert threads["source"] == "OMP_NUM_THREADS"
    assert np.show_config(mode="dicts")


def test_blas_record_is_built_once(monkeypatch):
    calls = {"n": 0}
    from live_battery import cpu_lane

    real = cpu_lane.blas_record

    def counted(backend):
        calls["n"] += 1
        return real(backend)

    monkeypatch.setattr(cpu_lane, "blas_record", counted)
    monkeypatch.setattr(cpu_lane, "measure_size", lambda gemm, **kwargs: {
        "inner_iters": 8,
        "warmup": 3,
        "reps": 5,
        "elapsed_reps_s": [0.05] * 5,
        "elapsed_s": 0.05,
        "per_op_s": 0.00625,
        "under_floor": False,
    })
    monkeypatch.setattr(cpu_lane, "_gemm_fn", lambda backend, size, fmt="fp32": (lambda: None))
    monkeypatch.setattr(cpu_lane, "available_backends", lambda: ["numpy-openblas"])
    out = run_cpu_gemm("fp32", size=256, backend="numpy-openblas")
    assert calls["n"] == 1
    assert out["blas"]["backend"] == "numpy-openblas"
    assert out["threads"] is not out["blas"]


def test_cpu_clock_is_read_from_pinned_ccd_during_the_cell(tmp_path, monkeypatch):
    root = _fake_ccd_sysfs(tmp_path)
    for cpu, khz in ((0, 1000000), (1, 1100000), (2, 4000000), (3, 4100000)):
        freq = root / f"cpu{cpu}" / "cpufreq"
        freq.mkdir(parents=True)
        (freq / "scaling_cur_freq").write_text(str(khz) + "\n", encoding="utf-8")
    seen = {}
    from live_battery import cpu_lane

    real = cpu_lane.cpu_clocks_mhz

    def wrapped(cpus, sys_root="/sys/devices/system/cpu"):
        seen["cpus"] = list(cpus)
        seen["affinity_during"] = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        return real(cpus, sys_root=sys_root)

    monkeypatch.setattr(cpu_lane, "cpu_clocks_mhz", wrapped)
    monkeypatch.setattr(cpu_lane, "measure_size", lambda gemm, **kwargs: {
        "inner_iters": 8,
        "warmup": 3,
        "reps": 5,
        "elapsed_reps_s": [0.05] * 5,
        "elapsed_s": 0.05,
        "per_op_s": 0.00625,
        "under_floor": False,
    })
    monkeypatch.setattr(cpu_lane, "_gemm_fn", lambda backend, size, fmt="fp32": (lambda: None))
    monkeypatch.setattr(cpu_lane, "available_backends", lambda: ["numpy-openblas"])
    before = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    out = run_cpu_gemm(
        "fp32", size=256, backend="numpy-openblas",
        pin=True, ccd="frequency", sys_root=str(root))
    assert seen["cpus"] == [2, 3]
    assert out["cpu_clock_mhz"] == 4050.0
    assert out["pin"]["cpus"] == [2, 3]
    if before is not None:
        assert set(os.sched_getaffinity(0)) == before


def test_igpu_doubles_inner_iterations_until_the_rep_meets_the_floor(monkeypatch):
    from live_battery import igpu_lane

    clock = {"t": 0.0}

    def gemm():
        clock["t"] += 0.01

    monkeypatch.setattr(igpu_lane, "find_igpu", lambda torch: (0, None))
    monkeypatch.setattr(igpu_lane, "_igpu_gemm", lambda *args, **kwargs: gemm)
    out = run_igpu_gemm(object(), fmt="fp32", size=256, clock=lambda: clock["t"])
    row = out["sizes"][0]
    assert row["inner_iters"] >= 5
    assert row["elapsed_s"] >= MIN_REP_S
    assert row["per_op_s"] < MIN_REP_S
    assert row["under_floor"] is False
    assert out["coverage_status"] == "measured"
    assert out["elapsed_s"] == row["elapsed_s"]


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
