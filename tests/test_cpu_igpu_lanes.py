"""CPU and iGPU lanes. No owner GPU required."""
from __future__ import annotations

from live_battery.cpu_lane import available_backends, pin_ccd, run_cpu_gemm, x3d_ccd_cpus
from live_battery.igpu_lane import find_igpu, run_igpu_gemm
from live_battery.soak import run_cell


def test_cpu_lane_records_missing_backend_as_wall():
    out = run_cpu_gemm("fp32", backend="aocl-blis")
    assert out["status"] == "wall"
    assert "not present" in out["wall_reason"]
    assert out["device_run"] is False


def test_numpy_or_torch_cpu_lane_measures_when_present():
    backends = available_backends()
    if "numpy-openblas" in backends:
        out = run_cpu_gemm("fp32", size=8, backend="numpy-openblas")
    elif "torch-cpu" in backends:
        out = run_cpu_gemm("fp32", size=8, backend="torch-cpu")
    else:
        out = run_cpu_gemm("fp32", size=8, backend="numpy-openblas")
        assert out["status"] == "wall"
        assert out["device_run"] is False
        return
    assert out["status"] == "ok"
    assert out["coverage_status"] == "measured"
    assert out["device_run"] is True
    assert out["metric"] is not None


def test_ccd_pin_option_is_recorded():
    skipped = pin_ccd(False)
    assert skipped["pinned"] is False
    recorded = pin_ccd(True)
    assert "cpus" in recorded
    assert recorded["pinned"] in (True, False)
    assert isinstance(x3d_ccd_cpus("/no/such/cpu"), list)


def test_igpu_lane_walls_when_gfx1036_is_absent():
    index, reason = find_igpu(None)
    assert index is None
    assert "torch" in reason
    out = run_igpu_gemm(None)
    assert out["status"] == "wall"
    assert out["device_run"] is False
    assert "gfx1036" in out["wall_reason"] or "torch" in out["wall_reason"]


def test_soak_runs_cpu_cell_instead_of_leaving_it_planned():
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
    assert out["coverage_status"] in ("measured", "wall")
    assert out.get("wall_reason") != "CPU torch lane is planned and not yet measured"
