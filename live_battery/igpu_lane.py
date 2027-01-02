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


def _igpu_gemm(torch, index, fmt, size):
    device = f"cuda:{index}"
    dtype_name = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16", "fp64": "float64"}.get(fmt, fmt)
    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        raise RuntimeError(f"torch has no dtype for {fmt}")
    try:
        a = torch.randn(size, size, device=device, dtype=dtype)
        b = torch.randn(size, size, device=device, dtype=dtype)
    except Exception as exc:
        raise RuntimeError(f"iGPU cannot build {fmt} inputs: {type(exc).__name__}: {exc}") from exc

    def gemm():
        torch.matmul(a, b)
        torch.cuda.synchronize()

    return gemm


def run_igpu_gemm(torch, fmt="fp32", size=None, sizes=None, clock=None, processor="gfx1036"):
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
    from live_battery.cpu_lane import MIN_REP_S, measure_size, sweep_sizes
    chosen = (int(size),) if size else tuple(sizes or sweep_sizes())
    compute = fmt or "fp32"
    rows = []
    for edge in chosen:
        gemm = _igpu_gemm(torch, index, compute, edge)
        timed = measure_size(gemm, **({} if clock is None else {"clock": clock}))
        per_op = timed["per_op_s"] or 0.0
        ops = 2.0 * edge * edge * edge
        metric = ops / per_op / 1e12 if per_op > 0 else None
        # The floor applies to the whole timed rep, after inner iterations
        # have been doubled. A short single op is not noise by itself.
        status = "noise" if timed["under_floor"] else "ok"
        rows.append({
            "size": edge,
            "status": status,
            "metric": metric,
            "metric_unit": "TFLOP/s",
            **timed,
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
        "per_op_s": None if headline is None else headline["per_op_s"],
        "sizes": rows,
        "sweep": list(chosen),
        "processor": "gfx1036",
        "device_run": coverage == "measured",
        "timing_floor_s": MIN_REP_S,
        "wall_reason": None if coverage == "measured" else (
            reason or "rep stayed under the 50 ms timing floor"),
    }
