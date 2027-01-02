"""iGPU lane. Runs only when torch can see the gfx1036 device."""
from __future__ import annotations


def find_igpu(torch):
    if torch is None or not getattr(torch, "cuda", None) or not torch.cuda.is_available():
        return None, "no torch GPU device is visible"
    for index in range(int(torch.cuda.device_count())):
        props = torch.cuda.get_device_properties(index)
        arch = str(getattr(props, "gcnArchName", "") or getattr(props, "name", ""))
        if "gfx1036" in arch or "igpu" in arch.lower():
            return index, None
    return None, "gfx1036 iGPU is not visible to this torch build"


def run_igpu_gemm(torch, fmt="fp32", size=None, sizes=None):
    index, reason = find_igpu(torch)
    if index is None:
        return {
            "status": "wall",
            "coverage_status": "wall",
            "metric": None,
            "wall_reason": reason,
            "device_run": False,
            "processor": "gfx1036",
        }
    from live_battery.cpu_lane import MIN_REP_S, MIN_REPS, sweep_sizes
    from live_battery.runner import TorchLiveRunner
    runner = TorchLiveRunner(torch_mod=torch, device_index=index)
    cell = {"id": "igpu", "format": fmt if fmt in ("fp16", "fp32", "bf16") else "fp32",
            "family": "pick_atlas", "layout": "NN"}
    chosen = (int(size),) if size else tuple(sizes or sweep_sizes())
    rows = []
    for edge in chosen:
        outcome = dict(runner.run(cell, size=edge, reps=MIN_REPS, stage=2))
        elapsed = outcome.get("elapsed_s")
        under = elapsed is None or float(elapsed) < MIN_REP_S
        rows.append({
            "size": edge,
            "status": "noise" if under and outcome.get("status") == "ok" else outcome.get("status"),
            "metric": outcome.get("metric"),
            "elapsed_s": elapsed,
            "warmup": outcome.get("warmup"),
            "reps": outcome.get("reps"),
            "inner_iters": outcome.get("inner_iters"),
            "wall_reason": outcome.get("wall_reason"),
        })
    ok_rows = [row for row in rows if row["status"] == "ok"]
    noise_rows = [row for row in rows if row["status"] == "noise"]
    if noise_rows and not ok_rows:
        status, coverage = "noise", "noise"
    elif noise_rows:
        status, coverage = "suspect", "suspect"
    elif ok_rows:
        status, coverage = "ok", "measured"
    else:
        status, coverage = "wall", "wall"
    headline = ok_rows[-1] if ok_rows else None
    return {
        "status": status,
        "coverage_status": coverage,
        "metric": None if headline is None else headline["metric"],
        "metric_unit": "TFLOP/s",
        "elapsed_s": None if headline is None else headline["elapsed_s"],
        "sizes": rows,
        "sweep": list(chosen),
        "processor": "gfx1036",
        "device_run": coverage == "measured",
        "timing_floor_s": MIN_REP_S,
        "wall_reason": None if coverage == "measured" else (
            reason or "rep stayed under the 50 ms timing floor"),
    }
