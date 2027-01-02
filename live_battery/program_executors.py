"""Executors for Joe's inventory programs.

Each executor takes processor, format, input set, and backend. A combo
that cannot exist is impossible. A runtime miss is blocked-env or failed.
The archive is not imported.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from live_battery.codec import can_emulate
from live_battery.joe_timing import REPS, joe_cell

CENSUS_PROGRAMS = (
    "Census and layouts (battery torch lane)",
    "All-format battery (sessions 1-5)",
    "FP8 hammer",
)

# Copied from Joe's census, all-format, and FP8 hammer shape lists.
PROGRAM_SHAPES = {
    "Census and layouts (battery torch lane)": (
        (2048, 2048, 2048),
        (4096, 4096, 4096),
        (2048, 2048, 4096),
    ),
    "All-format battery (sessions 1-5)": (
        (4096, 4096, 4096),
        (1024, 4096, 4096),
        (256, 4096, 4096),
        (64, 2048, 2048),
        (512, 512, 512),
        (2048, 2048, 4096),
    ),
    "FP8 hammer": (
        (512, 512, 4096),
        (2048, 2048, 4096),
        (128, 128, 16384),
        (1024, 4096, 2048),
        (4096, 11008, 4096),
        (256, 256, 8192),
    ),
}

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

# Impossible is only for a combo that cannot exist.
IMPOSSIBLE_MARKERS = (
    "does not run on",
    "is a CPU backend",
    "cublas needs an NVIDIA GPU",
    "onemkl is an Intel CPU backend",
    "not a GEMM measurement",
    "has no native GEMM and no emulation codec",
    "has no fp8 instruction and",
)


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
        "layout": cell.get("layout") or "NN",
    }
    row.update(extra)
    return row


def torch_index_for_processor(torch, processor):
    """Return the torch index whose gcnArchName contains the processor id."""
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        return None
    for index in range(int(cuda.device_count())):
        props = cuda.get_device_properties(index)
        arch = str(getattr(props, "gcnArchName", "") or getattr(props, "name", ""))
        if processor and processor in arch:
            return index
    return None


def _structural_reason(cell):
    processor = cell.get("processor")
    backend = cell.get("backend")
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
    return None


def real_tensor_path(cell):
    if cell.get("tensor_path"):
        return Path(cell["tensor_path"])
    root = Path(os.environ.get("ANYCHIP_REAL_TENSORS") or (Path.home() / ".anychip" / "real-tensors"))
    return root / str(cell.get("format") or "tensor") / "real-tensor.npy"


def _real_tensor_status(cell):
    path = real_tensor_path(cell)
    if not path.is_file():
        return _result(
            cell, "needs-input",
            f"real-tensor input is absent; expected {path}",
            expected_path=str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = cell.get("tensor_sha256")
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not expected and sidecar.is_file():
        expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
    if expected and expected.replace("sha256:", "") != digest:
        return _result(
            cell, "failed",
            f"real-tensor sha256 mismatch for {path}",
            expected_path=str(path), tensor_sha256=digest)
    return None


def execute_census_program(cell, *, runner=None):
    blocked = _structural_reason(cell)
    if blocked:
        return _result(cell, "impossible", blocked)
    if cell.get("input_set") == "real-tensor":
        missing = _real_tensor_status(cell)
        if missing:
            return missing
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
            f"{backend} does not run on cpu-9900x3d for this census torch path")
    if processor != "cpu-9900x3d" and backend != "torch":
        return _result(
            cell, "impossible",
            f"{backend} does not run on {processor} for this census torch path")
    return _measure(cell, runner)


def _bind_runner(cell, runner):
    processor = cell.get("processor")
    if runner is not None:
        return runner, None
    try:
        from live_battery.runner import TorchLiveRunner, import_torch
        torch = import_torch()
    except Exception as exc:
        return None, f"torch import failed: {type(exc).__name__}: {exc}"
    if processor == "cpu-9900x3d":
        return None, "cpu-9900x3d census path needs a CPU runner; GPU device 0 is not the CPU"
    index = torch_index_for_processor(torch, processor)
    if index is None:
        return None, f"{processor} is not visible to this torch build"
    return TorchLiveRunner(torch_mod=torch, device_index=index), None


def _measure(cell, runner):
    bound, reason = _bind_runner(cell, runner)
    if bound is None:
        return _result(cell, "blocked-env", reason)
    runner = bound
    if not getattr(runner, "ready", False):
        return _result(
            cell, "blocked-env",
            f"{cell.get('processor')} runner is not ready: "
            + str(getattr(runner, "ready_reason", None) or "no torch device"))
    actual_arch = str(getattr(runner, "gfx_id", "") or "")
    actual_name = getattr(runner, "device_name", None)
    processor = cell.get("processor")
    if processor != "cpu-9900x3d" and processor not in actual_arch:
        return _result(
            cell, "failed",
            f"requested {processor} but timed device arch is {actual_arch or 'unknown'}",
            device_name=actual_name, device_arch=actual_arch)
    shapes = PROGRAM_SHAPES.get(cell.get("program")) or ((2048, 2048, 2048),)
    layout = cell.get("layout") or "NN"
    rows = []
    try:
        for m, n, k in shapes:
            spec = joe_cell({
                "id": cell["id"],
                "format": cell.get("format"),
                "family": "pick_atlas",
                "layout": layout,
                "input_set": cell.get("input_set") or "normal",
                "m": m, "n": n, "k": k,
                "out_dtype": "float32" if str(cell.get("format") or "").startswith("fp8") else None,
            })
            outcome = dict(runner.run(spec, size=max(m, n, k), reps=REPS, stage=2))
            outcome["shape"] = [m, n, k]
            rows.append(outcome)
    except Exception as exc:
        return _result(
            cell, "failed",
            f"{type(exc).__name__}: {exc}",
            device_name=actual_name, device_arch=actual_arch)
    headline = rows[-1]
    status = headline.get("status")
    if status == "ok":
        coverage, reason = "measured", None
    elif status == "emulated" and (headline.get("emulation") or {}).get("verified"):
        coverage, reason = "emulated", None
    elif status == "needs-emulation":
        coverage, reason = "failed", headline.get("wall_reason") or "emulation was not verified"
    else:
        coverage, reason = "failed", headline.get("wall_reason") or "program cell produced no metric"
    result = _result(
        cell, coverage, reason, metric=headline.get("metric"),
        device_name=actual_name, device_arch=actual_arch,
        shapes=[row.get("shape") for row in rows],
        shape_rows=rows,
    )
    result["timing"] = "joe"
    result["warmup"] = headline.get("warmup")
    result["reps"] = headline.get("reps")
    result["layout"] = layout
    return result


def _emulate(cell, runner, reason):
    measured = _measure(cell, runner)
    if measured.get("coverage_status") == "emulated":
        measured["wall_reason"] = reason
        return measured
    if measured.get("coverage_status") == "measured":
        measured["wall_reason"] = None
        return measured
    measured["coverage_status"] = measured.get("coverage_status") or "failed"
    if measured["coverage_status"] == "impossible":
        measured["coverage_status"] = "failed"
    measured["status"] = measured["coverage_status"]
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
