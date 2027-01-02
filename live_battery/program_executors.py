"""Executors for Joe's inventory programs.

Each executor takes processor, format, input set, and backend. A combo
that cannot run returns a specific reason. Runnable copies live here;
the archive is not imported.
"""
from __future__ import annotations

from live_battery.codec import can_emulate
from live_battery.joe_timing import REPS, joe_cell

CENSUS_PROGRAMS = (
    "Census and layouts (battery torch lane)",
    "All-format battery (sessions 1-5)",
    "FP8 hammer",
)

NON_COMPUTE = {
    "Non-compute goals (money, cleanup, art, editor)": "money, cleanup, art, or editor work",
    "Non-compute: mailbox / restore": "mailbox or restore work",
    "Shared GPU queue via Dropbox": "Dropbox queue transport",
    "GitHub / packaging helpers": "GitHub packaging",
    "GitHub bot scan": "GitHub bot scan",
    "Non-compute: email cleanup": "email cleanup",
    "AnyChip harvest": "repository harvest",
}

NATIVE_FORMATS = {
    "fp16", "fp32", "bf16", "fp64", "int8", "fp8_e4m3", "fp8_e5m2",
}


def _result(cell, status, reason, **extra):
    row = {
        "cell_id": cell["id"],
        "status": status,
        "coverage_status": status,
        "wall_reason": reason,
        "metric": extra.pop("metric", None),
        "program": cell.get("program"),
        "processor": cell.get("processor"),
        "format": cell.get("format"),
        "input_set": cell.get("input_set"),
        "backend": cell.get("backend"),
        "lane": cell.get("program"),
        "timing": "joe",
    }
    row.update(extra)
    return row


def _processor_reason(cell):
    processor = cell.get("processor")
    backend = cell.get("backend")
    fmt = cell.get("format")
    if processor == "cpu-9900x3d" and backend not in (
            "torch-cpu", "numpy-openblas", "onednn", "aocl-blis", "onemkl", "ggml"):
        return (
            f"{backend} does not run on cpu-9900x3d; "
            "the CPU program path is torch-cpu, numpy-openblas, onednn, aocl-blis, onemkl, or ggml"
        )
    if processor in ("gfx1201", "gfx1010", "gfx1036") and backend in (
            "torch-cpu", "numpy-openblas", "onednn", "aocl-blis", "onemkl"):
        return f"{backend} is a CPU backend and does not run on {processor}"
    if backend == "cublas":
        return f"cublas needs an NVIDIA GPU; {processor} is not an NVIDIA device"
    if backend == "onemkl" and processor != "cpu-9900x3d":
        return f"onemkl is an Intel CPU backend and does not run on {processor}"
    if processor == "gfx1010" and fmt in ("fp8_e4m3", "fp8_e5m2") and backend == "torch":
        return None
    return None


def _input_reason(cell):
    inputs = cell.get("input_set")
    if inputs == "real-tensor":
        return "real-tensor inputs are referenced by path and sha256 and are not committed"
    if inputs == "nan-inf" and cell.get("backend") not in (
            "torch", "torch-cpu", "hipblaslt", "rocblas"):
        return f"NaN/Inf checks are not defined for backend {cell.get('backend')}"
    return None


def execute_census_program(cell, *, runner=None):
    blocked = _processor_reason(cell) or _input_reason(cell)
    if blocked:
        return _result(cell, "impossible", blocked)
    processor = cell.get("processor")
    fmt = cell.get("format")
    backend = cell.get("backend")
    if processor == "gfx1010" and fmt in ("fp8_e4m3", "fp8_e5m2"):
        if not can_emulate(fmt):
            return _result(
                cell, "impossible",
                f"gfx1010 has no {fmt} instruction and {fmt} has no emulation codec")
        return _emulate(cell, runner, (
            f"gfx1010 has no {fmt} instruction; emulated path is the float64 codec reference"
        ))
    if fmt not in NATIVE_FORMATS:
        if can_emulate(fmt):
            return _emulate(cell, runner, (
                f"{fmt} has no native GEMM on {processor}/{backend}; "
                "emulated path is the float64 codec reference"
            ))
        return _result(
            cell, "impossible",
            f"{fmt} has no native GEMM and no emulation codec on {processor}/{backend}")
    if backend not in ("torch", "torch-cpu"):
        return _result(
            cell, "needs-executor",
            f"{cell.get('program')} has no {backend} wrapper yet for {processor}/{fmt}/{cell.get('input_set')}")
    if processor == "cpu-9900x3d" and backend != "torch-cpu":
        return _result(
            cell, "impossible",
            f"census torch path on cpu-9900x3d uses torch-cpu, not {backend}")
    if processor != "cpu-9900x3d" and backend != "torch":
        return _result(
            cell, "impossible",
            f"census torch path on {processor} uses torch, not {backend}")
    return _measure(cell, runner)


def _measure(cell, runner):
    if runner is None:
        try:
            from live_battery.runner import TorchLiveRunner, import_torch
            runner = TorchLiveRunner(torch_mod=import_torch(), device_index=0)
        except Exception as exc:
            return _result(
                cell, "impossible",
                f"no torch device for {cell.get('processor')}: {type(exc).__name__}: {exc}")
    if not getattr(runner, "ready", False):
        return _result(
            cell, "impossible",
            f"{cell.get('processor')} is not visible to this torch build: "
            + str(getattr(runner, "ready_reason", None) or "no torch device"))
    spec = joe_cell({
        "id": cell["id"],
        "format": cell.get("format"),
        "family": "pick_atlas",
        "layout": "NT" if cell.get("format") in ("fp16", "bf16") else "NN",
        "out_dtype": "float32" if str(cell.get("format") or "").startswith("fp8") else None,
    })
    outcome = dict(runner.run(spec, size=32, reps=REPS, stage=2))
    status = outcome.get("status")
    if status == "ok":
        coverage = "measured"
        reason = None
    elif status == "emulated" and (outcome.get("emulation") or {}).get("verified"):
        coverage = "emulated"
        reason = None
    elif status in ("needs-emulation", "not-applicable", "impossible"):
        coverage = "impossible" if status == "not-applicable" else status
        reason = outcome.get("wall_reason") or status
    else:
        coverage = "wall"
        reason = outcome.get("wall_reason") or "census program cell produced no metric"
    outcome.update(_result(cell, coverage, reason, metric=outcome.get("metric")))
    outcome["coverage_status"] = coverage
    outcome["timing"] = "joe"
    outcome["warmup"] = outcome.get("warmup")
    outcome["reps"] = outcome.get("reps")
    return outcome


def _emulate(cell, runner, reason):
    measured = _measure(cell, runner)
    if measured.get("coverage_status") == "emulated":
        measured["wall_reason"] = reason
        return measured
    if measured.get("coverage_status") == "measured":
        # A native success is still a real result for this combo.
        measured["wall_reason"] = None
        return measured
    measured["coverage_status"] = "impossible"
    measured["status"] = "impossible"
    measured["wall_reason"] = (
        reason + "; emulation did not produce a verified result: "
        + str(measured.get("wall_reason") or measured.get("coverage_status"))
    )
    return measured


def execute_non_compute(cell, *, runner=None):
    kind = NON_COMPUTE[cell.get("program")]
    return _result(
        cell, "impossible",
        f"{cell.get('program')} is {kind}, not a GEMM measurement on "
        f"{cell.get('processor')}/{cell.get('format')}/{cell.get('input_set')}/{cell.get('backend')}")


def executor_for_program(name):
    if name in CENSUS_PROGRAMS:
        return execute_census_program
    if name in NON_COMPUTE:
        return execute_non_compute
    return None


def run_program(cell, *, runner=None):
    executor = executor_for_program(cell.get("program"))
    if executor is None:
        return _result(
            cell, "needs-executor",
            f"{cell.get('program')} has no executor yet for "
            f"{cell.get('processor')}/{cell.get('format')}/{cell.get('input_set')}/{cell.get('backend')}")
    return executor(cell, runner=runner)
