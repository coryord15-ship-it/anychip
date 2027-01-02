"""Torch GEMM runner. Lazy torch import; missing device is a wall."""
from __future__ import annotations

import statistics
import time

NATIVE_FLOAT = ("fp32", "fp16", "bf16", "fp64")
NATIVE_INT8 = ("int8",)
NATIVE_FP8 = ("fp8_e4m3", "fp8_e5m2")
WARMUP_ITERS = 3
NO_TORCH = "no torch device"


def summarize_reps(times):
    times = [float(t) for t in times]
    if not times:
        return {"median_s": None, "min_s": None, "max_s": None, "reps": []}
    return {
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
        "reps": times,
    }


def throughput(size, elapsed_s, *, integer=False, inner_iters=1, shape=None):
    """TFLOP/s or TOP/s from 2*M*N*K ops. `shape` is (m, n, k) when set."""
    if not elapsed_s or elapsed_s <= 0:
        return None
    if shape is None:
        m = n = k = float(size)
    else:
        m, n, k = (float(shape[0]), float(shape[1]), float(shape[2]))
    ops = 2.0 * m * n * k * float(inner_iters or 1)
    rate = ops / float(elapsed_s) / 1e12
    return {"value": rate, "unit": "TOP/s" if integer else "TFLOP/s"}


def inner_iters_for(size):
    """Repeat a tiny GEMM inside one timed rep so launch overhead is not the result."""
    size = int(size)
    if size <= 64:
        return 32
    if size <= 256:
        return 8
    return 1


def import_torch():
    try:
        import torch
        return torch
    except Exception:
        return None


def torch_device_ready(torch, index=0):
    if torch is None:
        return False, NO_TORCH
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        return False, NO_TORCH
    try:
        count = int(cuda.device_count())
    except Exception:
        return False, NO_TORCH
    if count <= 0 or index >= count:
        return False, NO_TORCH
    return True, None


def gfx_key(gfx_id):
    return str(gfx_id or "").split(":")[0].lower()


def gfx12_forbids_fnuz(gfx_id):
    """gfx12 faults the HIP FNUZ convert path. Use OCP fp8 only."""
    return gfx_key(gfx_id).startswith("gfx12")


def _dtype_for(torch, fmt, gfx_id=None):
    gfx = gfx_key(gfx_id)
    # gfx94x (MI300) uses FNUZ fp8. gfx12 uses OCP fp8 only, never FNUZ.
    fnuz = gfx.startswith("gfx94")
    if gfx12_forbids_fnuz(gfx) and "fnuz" in str(fmt or ""):
        return None
    mapping = {
        "fp32": getattr(torch, "float32", None),
        "fp16": getattr(torch, "float16", None),
        "bf16": getattr(torch, "bfloat16", None),
        "fp64": getattr(torch, "float64", None),
        "int8": getattr(torch, "int8", None),
        "fp8_e4m3": getattr(
            torch, "float8_e4m3fnuz" if fnuz else "float8_e4m3fn", None),
        "fp8_e5m2": getattr(
            torch, "float8_e5m2fnuz" if fnuz else "float8_e5m2", None),
        "fp8_e4m3_fnuz": None if gfx12_forbids_fnuz(gfx) else getattr(
            torch, "float8_e4m3fnuz", None),
        "fp8_e5m2_fnuz": None if gfx12_forbids_fnuz(gfx) else getattr(
            torch, "float8_e5m2fnuz", None),
    }
    dtype = mapping.get(fmt)
    if gfx12_forbids_fnuz(gfx) and dtype is not None and "fnuz" in dtype_label(dtype):
        return None
    return dtype


def dtype_label(value):
    text = str(value or "")
    return text.replace("torch.", "")


EXPECTED_DTYPES = {
    "fp32": ("float32", "fp32"),
    "fp16": ("float16", "fp16", "half"),
    "bf16": ("bfloat16", "bf16"),
    "fp64": ("float64", "fp64", "double"),
    "int8": ("int8",),
    "fp8_e4m3": ("float8_e4m3fn", "float8_e4m3fnuz", "fp8_e4m3"),
    "fp8_e5m2": ("float8_e5m2", "float8_e5m2fnuz", "fp8_e5m2"),
}

OCP_FP8_DTYPES = {
    "fp8_e4m3": ("float8_e4m3fn", "fp8_e4m3"),
    "fp8_e5m2": ("float8_e5m2", "fp8_e5m2"),
}


ISA_PREFIXES = (
    "amx_", "avx512_", "arm_", "neon_", "sve_", "sme_", "mve_", "cpu_",
)


def format_not_applicable(fmt, device_class="dgpu"):
    """CPU and ISA-specific formats are not GPU GEMM targets."""
    if device_class not in ("dgpu", "igpu", "soc-unified", None, ""):
        return False
    name = str(fmt or "")
    if name.startswith(ISA_PREFIXES):
        return True
    try:
        import dtype_registry
        entry = None
        for row in dtype_registry.load_registry()["types"]:
            if row.get("name") == name:
                entry = row
                break
    except Exception:
        entry = None
    if entry and entry.get("domain") == "cpu":
        return True
    return False


def integer_format(fmt):
    name = str(fmt or "")
    return name.startswith(("int", "uint")) or name in ("ternary",)


def _apply_layout(a, b, layout):
    """Return transposed views. Do not call contiguous(): that would
    materialize NN storage and hide the layout from the GEMM.

    BLAS labels: NT means A normal and B transposed. TN means A
    transposed and B normal. TT transposes both. transpose() is a view.
    """
    layout = (layout or "NN").upper()
    if layout in ("TN", "TT"):
        a = a.transpose(0, 1)
    if layout in ("NT", "TT"):
        b = b.transpose(0, 1)
    return a, b


def _stride(tensor):
    stride = getattr(tensor, "stride", None)
    if callable(stride):
        try:
            return list(stride())
        except Exception:
            return None
    return None


def _is_view(tensor):
    """A transposed operand is a view when its strides are not row-major."""
    stride = _stride(tensor)
    shape = getattr(tensor, "shape", None)
    if not stride or not shape or len(shape) != 2:
        return False
    return tuple(stride) != (int(shape[1]), 1)


def physical_layout(a, b):
    """Layout implied by the operand strides, not by the requested label."""
    a_t = _is_view(a)
    b_t = _is_view(b)
    if not a_t and not b_t:
        return "NN"
    if not a_t and b_t:
        return "NT"
    if a_t and not b_t:
        return "TN"
    return "TT"


def predicted_fp8_int8_layout(layout):
    """fp8/int8 store B as a column-major view, so NN and NT share one layout."""
    layout = (layout or "NN").upper()
    a_t = layout in ("TN", "TT")
    b_t = True
    if not a_t and b_t:
        return "NT"
    return "TT"


def column_major_view(b):
    """Return B as a column-major view. _scaled_mm and _int_mm require that.

    A row-major (N, K) tensor transposed with .t() is a (K, N) view with
    stride (1, K). No copy is made here.
    """
    stride = _stride(b)
    shape = getattr(b, "shape", None)
    if stride and shape and len(shape) == 2 and int(stride[0]) == 1:
        return b, False
    if hasattr(b, "t"):
        return b.t(), True
    return b.transpose(0, 1), True


def _tensor_range(tensor):
    try:
        data = tensor.detach() if hasattr(tensor, "detach") else tensor
        return [int(data.min()), int(data.max())]
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def _int8_diagnostics(torch, a, b):
    """Record the Joe int8 method so a later run can compare 78.8 with 235.9."""
    record = {
        "input_generator": "torch.randint(-8, 8)",
        "input_range": {"a": _tensor_range(a), "b": _tensor_range(b)},
        "b_operand": "bi.t()",
        "dispatched_op": "torch._int_mm(ai, bi.t())",
        "kernel_name": None,
        "kernel_reason": None,
        "backend": None,
    }
    try:
        from live_battery.blas import blas_stamp
        stamp = blas_stamp(torch)
        record["backend"] = stamp.get("blas_backend") or stamp.get("backend")
    except Exception as exc:
        record["backend"] = f"{type(exc).__name__}: {exc}"
    profiler = getattr(torch, "profiler", None)
    if profiler is None or not hasattr(profiler, "profile"):
        record["kernel_reason"] = "torch.profiler is not available"
        return record
    try:
        with profiler.profile() as prof:
            torch._int_mm(a, b)
            if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
        names = []
        for event in prof.key_averages():
            name = getattr(event, "key", None) or getattr(event, "name", None)
            if name:
                names.append(str(name))
        record["kernel_name"] = names[0] if names else None
        record["kernel_names"] = names[:8]
        if not names:
            record["kernel_reason"] = "torch.profiler returned no kernel name"
    except Exception as exc:
        record["kernel_reason"] = f"{type(exc).__name__}: {exc}"
    return record


def _sync(torch):
    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def _time_op(torch, fn):
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and cuda.is_available() and hasattr(cuda, "Event"):
        start = cuda.Event(enable_timing=True)
        end = cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        return float(start.elapsed_time(end)) / 1000.0
    _sync(torch)
    t0 = time.perf_counter()
    fn()
    _sync(torch)
    return time.perf_counter() - t0


class TorchLiveRunner:
    """Run planned GEMM cells on one torch device."""

    def __init__(self, *, torch_mod=None, device_index=0, device_info=None,
                 sampler=None, census=None):
        from live_battery.blas import ensure_hipblaslt_workspace
        ensure_hipblaslt_workspace()
        self.torch = torch_mod if torch_mod is not None else import_torch()
        self.device_index = int(device_index or 0)
        self.device_info = dict(device_info or {})
        self.sampler = sampler
        self.census = census or {}
        self.ready, self.ready_reason = torch_device_ready(
            self.torch, self.device_index)
        self.device_name = None
        self.gfx_id = self.device_info.get("alias_arch")
        if self.ready:
            try:
                props = self.torch.cuda.get_device_properties(self.device_index)
                self.device_name = getattr(props, "name", None)
                gfx = getattr(props, "gcnArchName", None) or getattr(
                    props, "gfx_arch", None)
                if gfx:
                    self.gfx_id = str(gfx).split(":")[0]
            except Exception:
                self.device_name = self.device_info.get("name")

    def setup_cost(self, cell, group_fields):
        return 0.0

    def _wall(self, reason):
        return {
            "status": "wall",
            "elapsed_s": 0.0,
            "setup_s": 0.0,
            "metric": None,
            "wall_reason": reason,
            "simulated": False,
            "device_name": self.device_name,
            "gfx_id": self.gfx_id,
        }

    def _needs_emulation(self, reason=None):
        return {
            "status": "needs-emulation",
            "elapsed_s": 0.0,
            "setup_s": 0.0,
            "metric": None,
            "wall_reason": reason or (
                "no native path and no verified emulation yet"),
            "run_path": "needs-emulation",
            "simulated": False,
            "device_name": self.device_name,
            "gfx_id": self.gfx_id,
        }

    def _fill(self, torch, shape, dtype, device, input_set):
        kind = input_set or "normal"
        if kind == "zeros" and hasattr(torch, "zeros"):
            return torch.zeros(*shape, device=device, dtype=dtype)
        if kind == "ones" and hasattr(torch, "ones"):
            return torch.ones(*shape, device=device, dtype=dtype)
        if kind == "uniform" and hasattr(torch, "rand"):
            return torch.rand(*shape, device=device, dtype=dtype)
        data = torch.randn(*shape, device=device, dtype=dtype)
        if kind == "heavy-tail":
            return data * data * data
        if kind == "denormal":
            return data * 1.0e-40
        if kind == "outliers":
            flat = data.reshape(-1)
            if hasattr(flat, "__setitem__") and len(shape) == 2:
                flat[0] = 1.0e6
            return data
        if kind == "nan-inf":
            flat = data.reshape(-1)
            if hasattr(flat, "__setitem__"):
                flat[0] = float("nan")
                if flat.numel() > 1:
                    flat[1] = float("inf")
            return data
        return data

    def _make_inputs(self, fmt, size, layout, *, compute_fmt=None, shape=None):
        torch = self.torch
        use = compute_fmt or fmt
        dtype = _dtype_for(torch, use, self.gfx_id)
        if (fmt in NATIVE_FP8 or "fnuz" in str(fmt)) and dtype is None:
            raise RuntimeError(
                f"no allowed fp8 dtype for {fmt} on {self.gfx_id or 'this device'}")
        if shape is None:
            m = n = k = int(size)
        else:
            m, n, k = (int(shape[0]), int(shape[1]), int(shape[2]))
        device = f"cuda:{self.device_index}"
        if fmt in NATIVE_INT8 and compute_fmt is None:
            a = torch.randint(-8, 8, (m, k), dtype=dtype, device=device)
            # Store B as (N, K) row-major so .t() is the column-major (K, N)
            # view that _int_mm requires. The transpose is a view.
            b_row = torch.randint(-8, 8, (n, k), dtype=dtype, device=device)
            b, _ = column_major_view(b_row)
        elif fmt in NATIVE_FP8 and compute_fmt is None:
            a = torch.randn(m, k, device=device, dtype=torch.float16).to(dtype)
            b_row = torch.randn(n, k, device=device, dtype=torch.float16).to(dtype)
            b, _ = column_major_view(b_row)
        else:
            fill = dtype or torch.float32
            inputs = getattr(self, "_input_set", None) or "normal"
            a = self._fill(torch, (m, k), fill, device, inputs)
            b = self._fill(torch, (k, n), fill, device, inputs)
        if fmt in NATIVE_INT8 + NATIVE_FP8 and compute_fmt is None:
            # Layout still applies to A. B is already the column-major view
            # _scaled_mm and _int_mm require. NT/TT additionally transpose A
            # only when the layout says A is transposed; B stays a view.
            layout_name = (layout or "NN").upper()
            if layout_name in ("TN", "TT"):
                a = a.transpose(0, 1)
            return a, b
        return _apply_layout(a, b, layout)

    def _matmul(self, fmt, a, b):
        torch = self.torch
        if fmt in NATIVE_INT8:
            if not callable(getattr(torch, "_int_mm", None)):
                raise RuntimeError("torch._int_mm is not available in this torch build")
            return torch._int_mm(a, b)
        if fmt in NATIVE_FP8:
            if not callable(getattr(torch, "_scaled_mm", None)):
                raise RuntimeError("torch._scaled_mm is not available in this torch build")
            scale = torch.tensor(1.0, device=a.device, dtype=torch.float32)
            requested = getattr(self, "_fp8_out_dtype", None)
            if requested in ("bfloat16", "bf16"):
                out_dtype = getattr(torch, "bfloat16", None) or torch.float16
            else:
                # Joe's census and hammer harness use float32 output.
                out_dtype = torch.float32
            return torch._scaled_mm(
                a, b, scale_a=scale, scale_b=scale, out_dtype=out_dtype)
        return torch.matmul(a, b)

    def _try_native(self, fmt, size=32):
        if fmt in NATIVE_FLOAT:
            a, b = self._make_inputs(fmt, size, "NN")
            self._matmul(fmt, a, b)
            _sync(self.torch)
            return True
        if fmt in NATIVE_INT8 + NATIVE_FP8:
            a, b = self._make_inputs(fmt, size, "NN")
            self._matmul(fmt, a, b)
            _sync(self.torch)
            return True
        return False

    def _try_emulated(self, fmt, size=32):
        # Real upcast path: build the storage dtype when torch has it,
        # otherwise build fp32, then compute in fp32.
        storage = fmt if _dtype_for(self.torch, fmt) is not None else "fp32"
        a, b = self._make_inputs(fmt, size, "NN", compute_fmt="fp32")
        if storage != "fp32" and _dtype_for(self.torch, storage) is not None:
            a = a.to(_dtype_for(self.torch, storage)).to(self.torch.float32)
            b = b.to(_dtype_for(self.torch, storage)).to(self.torch.float32)
        self.torch.matmul(a, b)
        _sync(self.torch)
        return True

    def path_for(self, fmt):
        cached = (self.census.get("formats") or {}).get(fmt)
        if cached:
            return cached.get("run_path"), cached.get("reason")
        if not self.ready:
            return "wall", self.ready_reason or NO_TORCH
        if format_not_applicable(fmt, self.device_info.get("class") or "dgpu"):
            return "not-applicable", (
                f"{fmt} is a CPU or ISA-specific format and is not applicable "
                "on this GPU target")
        try:
            if self._try_native(fmt):
                return "native", None
        except Exception as exc:
            native_reason = f"{type(exc).__name__}: {exc}"
        else:
            dtype = _dtype_for(self.torch, fmt, self.gfx_id)
            native_reason = (
                f"torch has no native GEMM for {fmt}"
                + (f" (dtype {dtype_label(dtype)}, gfx {self.gfx_id})" if fmt.startswith("fp8") else "")
            )
        # Native success already returned. A native miss stays
        # needs-emulation here so the census keeps the native reason.
        # run() may attach a separate emulated result after that miss.
        return "needs-emulation", native_reason

    def run(self, cell, *, size, reps, stage):
        try:
            return self._run(cell, size=size, reps=reps, stage=stage)
        except Exception as exc:
            failed = self._wall(f"{type(exc).__name__}: {exc}")
            failed["metric"] = None
            return failed

    def _run(self, cell, *, size, reps, stage):
        if not self.ready:
            return self._wall(self.ready_reason or NO_TORCH)
        family = cell.get("family")
        fmt = cell.get("format")
        # Planned GEMM families and the fp16 sentinel are measurable.
        gemm_families = {
            "rank_flip_block_scale", "floor_ceiling_census", "scale_statistics",
            "accumulator_autopsy", "lane_schism", "pick_atlas", "role_grading",
            "sentinel", "sentinel_set",
        }
        if family not in gemm_families:
            return self._wall(
                f"no live harness for non-GEMM cell type {family}")
        path, reason = self.path_for(fmt)
        if path == "wall":
            return self._wall(reason or NO_TORCH)
        if path == "not-applicable":
            return {
                "status": "not-applicable",
                "elapsed_s": 0.0,
                "setup_s": 0.0,
                "metric": None,
                "wall_reason": reason,
                "run_path": "not-applicable",
                "simulated": False,
                "device_name": self.device_name,
                "gfx_id": self.gfx_id,
            }
        if path in ("unsupported", "needs-emulation"):
            from live_battery.codec import can_emulate
            if (
                path == "needs-emulation"
                and can_emulate(fmt)
                and not isinstance(getattr(self.torch, "float64", None), str)
            ):
                return self._run_emulated(cell, fmt, size, reps, stage, reason)
            return self._needs_emulation(reason)

        torch = self.torch
        self._fp8_out_dtype = cell.get("out_dtype")
        self._input_set = cell.get("input_set") or "normal"
        setup_t0 = time.perf_counter()
        compute_fmt = "fp32" if path == "emulated" else fmt
        shape = None
        if cell.get("m") and cell.get("n") and cell.get("k"):
            shape = (int(cell["m"]), int(cell["n"]), int(cell["k"]))
        a, b = self._make_inputs(
            fmt, int(size), cell.get("layout"),
            compute_fmt=compute_fmt if path == "emulated" else None,
            shape=shape)
        if path == "emulated":
            a = a.to(torch.float32)
            b = b.to(torch.float32)
        setup_s = time.perf_counter() - setup_t0
        physical = physical_layout(a, b)
        if fmt in NATIVE_FP8 + NATIVE_INT8 and path == "native" and physical in ("TN", "TT"):
            op = "torch._scaled_mm" if fmt in NATIVE_FP8 else "torch._int_mm"
            return {
                "status": "not-applicable",
                "elapsed_s": 0.0,
                "setup_s": setup_s,
                "metric": None,
                "wall_reason": (
                    f"{op} rejects transposed A; requested {cell.get('layout')} "
                    f"is physical layout {physical}"
                ),
                "run_path": "not-applicable",
                "requested_layout": cell.get("layout"),
                "physical_layout": physical,
                "layout": physical,
                "needs_executor": "hipblaslt-direct",
                "needs_executor_reason": (
                    "hipBLASLt-direct path for transposed-A layouts is not built yet"
                ),
                "simulated": False,
                "device_name": self.device_name,
                "gfx_id": self.gfx_id,
                "a_stride": _stride(a),
                "b_stride": _stride(b),
                "a_view": _is_view(a),
                "b_view": _is_view(b),
            }
        dtype_error = self._dtype_mismatch(fmt, a, b, path)
        if dtype_error:
            failed = self._wall(dtype_error)
            failed["a_dtype"] = dtype_label(getattr(a, "dtype", None))
            failed["b_dtype"] = dtype_label(getattr(b, "dtype", None))
            failed["compute_path"] = path
            return failed

        def one():
            if path == "emulated":
                return torch.matmul(a, b)
            return self._matmul(fmt, a, b)

        edge = max(shape) if shape else int(size)
        joe = cell.get("timing") == "joe"
        inner = 1 if joe else inner_iters_for(edge)

        def op():
            result = None
            for _ in range(inner):
                result = one()
            return result

        warmup = 3 if joe else WARMUP_ITERS
        for _ in range(warmup):
            op()
        _sync(torch)
        timed_sync = "cuda-event+synchronize" if (
            getattr(torch, "cuda", None) is not None
            and torch.cuda.is_available()
            and hasattr(torch.cuda, "Event")
        ) else "perf-counter+synchronize"

        times = []
        cell_t0 = time.time()
        sampler_t0 = None
        if self.sampler and self.sampler.started is not None:
            sampler_t0 = cell_t0 - self.sampler.started
        timed_reps = 7 if joe else max(5, int(reps))
        deep_size = (not joe) and edge >= 4096
        if deep_size:
            timed_reps = max(11, timed_reps)
        for _ in range(timed_reps):
            if joe or not deep_size:
                times.append(_time_op(torch, op))
                continue
            # Deep tier: keep each rep long enough that launch noise is small,
            # then report the per-op time so throughput stays comparable.
            spent = 0.0
            loops = 0
            while spent < 0.05 and loops < 64:
                spent += _time_op(torch, op)
                loops += 1
            times.append(spent / max(loops, 1))
        _sync(torch)
        stats = summarize_reps(times)
        elapsed = stats["median_s"] or 0.0
        out = one()
        dtype_error = self._dtype_mismatch(fmt, a, b, path, out)
        if dtype_error:
            failed = self._wall(dtype_error)
            failed["a_dtype"] = dtype_label(getattr(a, "dtype", None))
            failed["b_dtype"] = dtype_label(getattr(b, "dtype", None))
            failed["out_dtype"] = dtype_label(getattr(out, "dtype", None))
            failed["compute_path"] = "torch.matmul" if path != "native" or fmt not in NATIVE_INT8 + NATIVE_FP8 else (
                "torch._int_mm" if fmt in NATIVE_INT8 else "torch._scaled_mm")
            return failed
        integer = integer_format(fmt) and path == "native"
        rate = throughput(
            int(size), elapsed, integer=integer, inner_iters=inner, shape=shape)
        flop_m, flop_n, flop_k = shape if shape else (int(size), int(size), int(size))
        flop_count = 2 * int(flop_m) * int(flop_n) * int(flop_k) * int(inner)
        power = None
        power_note = None
        if self.sampler and sampler_t0 is not None:
            power = self.sampler.average_power(
                sampler_t0, time.time() - self.sampler.started)
            if power is None:
                power_note = (
                    "per-cell power unavailable: no hwmon sample fell in "
                    "this cell window"
                )
        metric = None if rate is None else rate["value"]
        return {
            "status": "ok",
            "elapsed_s": elapsed,
            "setup_s": setup_s,
            "metric": metric,
            "metric_unit": None if rate is None else rate["unit"],
            "elapsed_reps_s": stats["reps"],
            "elapsed_median_s": stats["median_s"],
            "elapsed_min_s": stats["min_s"],
            "elapsed_max_s": stats["max_s"],
            "run_path": path,
            "emulation": reason if path == "emulated" else None,
            "power_w_avg": power,
            "power_note": power_note,
            "wall_reason": None,
            "simulated": False,
            "device_name": self.device_name,
            "gfx_id": self.gfx_id,
            "warmup": warmup,
            "reps": timed_reps,
            "inner_iters": inner,
            "timing": "joe" if joe else "engine",
            "timing_note": (
                "Joe timing: 3 warm-ups, 7 reps, one event pair per rep, median"
                if joe else None
            ),
            "int8_diagnostics": (
                _int8_diagnostics(torch, a, b)
                if fmt in NATIVE_INT8 and path == "native" else None
            ),
            "stage": stage,
            "layout": physical_layout(a, b),
            "requested_layout": cell.get("layout"),
            "physical_layout": physical_layout(a, b),
            "a_dtype": dtype_label(getattr(a, "dtype", None)),
            "b_dtype": dtype_label(getattr(b, "dtype", None)),
            "out_dtype": dtype_label(getattr(out, "dtype", None)),
            "compute_path": (
                "torch._int_mm" if fmt in NATIVE_INT8 and path == "native"
                else "torch._scaled_mm" if fmt in NATIVE_FP8 and path == "native"
                else "torch.matmul"
            ),
            "shape": list(shape) if shape else [int(size), int(size), int(size)],
            "nan_check": "native-lane-only",
            "a_stride": _stride(a),
            "b_stride": _stride(b),
            "a_view": _is_view(a),
            "b_view": _is_view(b),
            "timing_sync": timed_sync,
            "flop_count": flop_count,
            "inner_iters": inner,
            "sclk_mhz": self._sclk_mhz(),
            **__import__("live_battery.blas", fromlist=["blas_stamp"]).blas_stamp(
                self.torch),
        }

    def _as_matrix(self, tensor):
        data = tensor.detach() if hasattr(tensor, "detach") else tensor
        if hasattr(data, "cpu"):
            data = data.cpu()
        if hasattr(data, "tolist"):
            return data.tolist()
        raise RuntimeError("emulated GEMM needs tensor values")

    def _run_emulated(self, cell, fmt, size, reps, stage, reason):
        from live_battery.codec import decode_matrix, encode_tensor, int_spec, quantize_matrix
        from live_battery.emulate import verify_against_reference

        torch = self.torch
        setup_t0 = time.perf_counter()
        a, b = self._make_inputs(fmt, int(size), cell.get("layout"), compute_fmt="fp32")
        a_codes = quantize_matrix(fmt, a.to(torch.float64))
        b_codes = quantize_matrix(fmt, b.to(torch.float64))
        integer = int_spec(fmt) is not None
        if integer:
            a_compute = a_codes.to(torch.int32)
            b_compute = b_codes.to(torch.int32)
        else:
            a_compute = decode_matrix(fmt, a_codes).to(torch.float32)
            b_compute = decode_matrix(fmt, b_codes).to(torch.float32)
        setup_s = time.perf_counter() - setup_t0

        def gemm():
            return a_compute @ b_compute

        def full():
            product = gemm()
            if integer:
                return product
            return encode_tensor(fmt, product)

        for _ in range(WARMUP_ITERS):
            full()
        _sync(torch)
        timed_reps = max(5, int(reps))
        full_times = []
        gemm_times = []
        encoded = None
        for _ in range(timed_reps):
            full_times.append(_time_op(torch, full))
            gemm_times.append(_time_op(torch, gemm))
            encoded = full()
        full_stats = summarize_reps(full_times)
        gemm_stats = summarize_reps(gemm_times)
        verdict = verify_against_reference(fmt, a_codes, b_codes, encoded)
        if not verdict["verified"]:
            failed = self._needs_emulation(
                "emulation verification failed: "
                f"max_abs_err={verdict.get('max_abs_err')} "
                f"tolerance={verdict.get('tolerance')}")
            failed["emulation"] = verdict
            failed["native_failure_reason"] = reason
            failed["status"] = "needs-emulation"
            return failed
        elapsed = full_stats["median_s"] or 0.0
        rate = throughput(int(size), elapsed, inner_iters=1)
        return {
            "status": "emulated",
            "elapsed_s": elapsed,
            "setup_s": setup_s,
            "metric": None if rate is None else rate["value"],
            "metric_unit": None if rate is None else rate["unit"],
            "elapsed_reps_s": full_stats["reps"],
            "gemm_only_s": gemm_stats["median_s"],
            "gemm_only_reps_s": gemm_stats["reps"],
            "run_path": "emulated",
            "native_failure_reason": reason,
            "throughput_note": "emulated throughput is not hardware throughput",
            "emulation": {
                "codec": fmt,
                "compute": "int32" if integer else "fp32",
                "verified": True,
                "reference": verdict["reference"],
                "max_abs_err": verdict["max_abs_err"],
                "tolerance": verdict["tolerance"],
                "coverage": verdict["coverage"],
                "native_miss": reason,
            },
            "wall_reason": None,
            "simulated": False,
            "device_name": self.device_name,
            "gfx_id": self.gfx_id,
            "warmup": WARMUP_ITERS,
            "reps": timed_reps,
            "stage": stage,
            "layout": cell.get("layout"),
        }

    def _sclk_mhz(self):
        sampler = self.sampler
        if sampler is None:
            return None
        samples = getattr(sampler, "samples", None) or []
        if not samples:
            return None
        return samples[-1].get("sclk_mhz")

    def _dtype_mismatch(self, fmt, a, b, path, out=None):
        if path != "native":
            return None
        expected = EXPECTED_DTYPES.get(fmt)
        if gfx12_forbids_fnuz(self.gfx_id) and fmt in OCP_FP8_DTYPES:
            expected = OCP_FP8_DTYPES[fmt]
        if not expected:
            return None
        for label, tensor in (("a", a), ("b", b)):
            got = dtype_label(getattr(tensor, "dtype", None))
            if got and got not in expected:
                return (
                    f"{fmt} cell used {label}_dtype {got}, expected one of "
                    + ", ".join(expected)
                )
        if out is not None and fmt in NATIVE_FP8 and gfx12_forbids_fnuz(self.gfx_id):
            got = dtype_label(getattr(out, "dtype", None))
            if got and "fnuz" in got:
                return f"{fmt} cell used FNUZ dtype {got} on {self.gfx_id}"
        if out is not None and fmt in NATIVE_FLOAT:
            got = dtype_label(getattr(out, "dtype", None))
            if got and got not in expected:
                return (
                    f"{fmt} cell used out_dtype {got}, expected one of "
                    + ", ".join(expected)
                )
        return None
