"""CPU GEMM lane with the same timing floor as the GPU lane."""
from __future__ import annotations

import io
import os
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

WARMUP_ITERS = 3
MIN_REPS = 5
MIN_REP_S = 0.05
SWEEP_SIZES = (256, 1024, 2048, 4096)
EXTRA_SIZES = (8192,)
MAX_INNER = 1 << 16


def available_backends():
    found = []
    try:
        import torch  # noqa: F401
        found.append("torch-cpu")
    except Exception:
        pass
    try:
        import numpy  # noqa: F401
        found.append("numpy-openblas")
    except Exception:
        pass
    if _onednn_present():
        found.append("onednn")
    return found


def _onednn_present():
    for name in ("libdnnl.so", "libmkldnn.so"):
        for folder in ("/usr/lib", "/usr/local/lib", "/usr/lib/x86_64-linux-gnu"):
            if Path(folder, name).exists():
                return True
    return False


def _parse_cpu_list(text):
    cpus = []
    for part in text.split(","):
        if "-" in part:
            start, end = part.split("-", 1)
            cpus.extend(range(int(start), int(end) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def _l3_groups(sys_root="/sys/devices/system/cpu"):
    groups = {}
    root = Path(sys_root)
    if not root.is_dir():
        return groups
    for cpu in sorted(root.glob("cpu[0-9]*")):
        cache = cpu / "cache" / "index3"
        size_path = cache / "size"
        shared = cache / "shared_cpu_list"
        if not size_path.is_file() or not shared.is_file():
            continue
        size_text = size_path.read_text(encoding="utf-8").strip().upper()
        size = int(size_text[:-1]) * (1024 if size_text.endswith("K") else 1)
        if size_text.endswith("M"):
            size = int(size_text[:-1]) * 1024 * 1024
        cpus = tuple(_parse_cpu_list(shared.read_text(encoding="utf-8").strip()))
        groups[cpus] = max(groups.get(cpus, 0), size)
    return groups


def ccd_cpus(kind="cache", sys_root="/sys/devices/system/cpu"):
    """X3D cache CCD is the largest L3. The frequency CCD is the other L3."""
    groups = _l3_groups(sys_root)
    if not groups:
        return []
    ordered = sorted(groups.items(), key=lambda item: item[1], reverse=True)
    if kind == "frequency":
        if len(ordered) < 2:
            return []
        return list(ordered[-1][0])
    return list(ordered[0][0])


def x3d_ccd_cpus(sys_root="/sys/devices/system/cpu"):
    return ccd_cpus("cache", sys_root)


def _affinity():
    if hasattr(os, "sched_getaffinity"):
        return set(os.sched_getaffinity(0))
    return None


@contextmanager
def pin_cell(ccd=None, sys_root="/sys/devices/system/cpu"):
    """Pin this cell only, then restore the previous affinity."""
    previous = _affinity()
    record = {
        "pinned": False,
        "ccd": ccd,
        "cpus": None,
        "reason": "CCD pinning not requested",
    }
    try:
        if ccd:
            cpus = ccd_cpus(ccd, sys_root)
            record["cpus"] = cpus
            if not cpus:
                record["reason"] = f"no {ccd} CCD topology found"
            elif previous is None:
                record["reason"] = "sched_setaffinity is not available"
            else:
                os.sched_setaffinity(0, set(cpus))
                record["pinned"] = True
                record["reason"] = None
        yield record
    finally:
        if previous is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, previous)


def pin_ccd(enabled, ccd="cache"):
    """Discover the CCD list. Does not leave the process pinned."""
    if not enabled:
        return {"pinned": False, "ccd": None, "cpus": None, "reason": "CCD pinning not requested"}
    cpus = ccd_cpus(ccd)
    if not cpus:
        return {"pinned": False, "ccd": ccd, "cpus": [], "reason": f"no {ccd} CCD topology found"}
    return {"pinned": False, "ccd": ccd, "cpus": cpus, "reason": "pin is applied per cell and restored"}


def cpu_clock_mhz(cpu=0, sys_root="/sys/devices/system/cpu"):
    for name in ("cpufreq/scaling_cur_freq", "cpufreq/cpuinfo_cur_freq"):
        path = Path(sys_root) / f"cpu{cpu}" / name
        if path.is_file():
            try:
                return int(path.read_text(encoding="utf-8").strip()) / 1000.0
            except ValueError:
                return None
    return None


def cpu_clocks_mhz(cpus, sys_root="/sys/devices/system/cpu"):
    per_cpu = {int(cpu): cpu_clock_mhz(int(cpu), sys_root) for cpu in cpus or []}
    values = [value for value in per_cpu.values() if value is not None]
    return {
        "cpus": [int(cpu) for cpu in cpus or []],
        "per_cpu_mhz": per_cpu,
        "mhz": statistics.median(values) if values else None,
    }


def isa_path(cpuinfo="/proc/cpuinfo"):
    flags = ""
    path = Path(cpuinfo)
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("flags") or line.lower().startswith("features"):
                flags = line.split(":", 1)[-1].lower()
                break
    return {
        "avx512": "avx512f" in flags,
        "vnni": ("avx512_vnni" in flags) or ("avx512vnni" in flags),
        "bf16": ("avx512_bf16" in flags) or ("avx512bf16" in flags),
    }


def thread_count(backend):
    if backend == "torch-cpu":
        try:
            import torch
            return {"count": int(torch.get_num_threads()), "source": "torch.get_num_threads"}
        except Exception as exc:
            return {"count": None, "source": f"{type(exc).__name__}: {exc}"}
    try:
        from threadpoolctl import threadpool_info
        blas = [row for row in threadpool_info() if row.get("user_api") == "blas"]
        if blas and blas[0].get("num_threads") is not None:
            return {"count": int(blas[0]["num_threads"]), "source": "threadpoolctl"}
    except Exception:
        pass
    for name in (
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    ):
        value = os.environ.get(name)
        if value:
            try:
                return {"count": int(value), "source": name}
            except ValueError:
                return {"count": None, "source": name}
    return {"count": None, "source": "threadpoolctl absent and thread env vars unset"}


def blas_record(backend):
    record = {"backend": backend, "torch_config": None, "numpy_config": None}
    if backend == "torch-cpu":
        try:
            import torch
            buf = io.StringIO()
            torch.__config__.show(buf) if _show_accepts_file(torch.__config__.show) else None
            text = buf.getvalue()
            if not text:
                text = str(torch.__config__.show())
            record["torch_config"] = text
        except Exception as exc:
            record["torch_config"] = f"{type(exc).__name__}: {exc}"
    if backend == "numpy-openblas":
        record["numpy_config"] = numpy_blas_config()
    return record


def numpy_blas_config():
    try:
        import numpy as np
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    try:
        return np.show_config(mode="dicts")
    except TypeError:
        import contextlib
        import sys
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            np.show_config()
        return buf.getvalue()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def _show_accepts_file(fn):
    try:
        return fn.__code__.co_argcount >= 1
    except Exception:
        return False


def available_ram_bytes():
    path = Path("/proc/meminfo")
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return None


def sweep_sizes(ram_bytes=None):
    sizes = list(SWEEP_SIZES)
    ram = available_ram_bytes() if ram_bytes is None else ram_bytes
    if ram:
        for size in EXTRA_SIZES:
            need = 3 * size * size * 4
            if need < ram * 0.25:
                sizes.append(size)
    return tuple(sizes)


def _gemm_fn(backend, size, fmt="fp32"):
    if backend == "torch-cpu":
        import torch
        dtype_name = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16", "fp64": "float64"}.get(fmt, fmt)
        dtype = getattr(torch, dtype_name, None)
        if dtype is None:
            raise RuntimeError(f"torch has no dtype for {fmt}")
        a = torch.randn(size, size, dtype=dtype)
        b = torch.randn(size, size, dtype=dtype)

        def gemm():
            return torch.matmul(a, b)
        return gemm
    if backend == "numpy-openblas":
        import numpy as np
        a = np.random.randn(size, size).astype("float32")
        b = np.random.randn(size, size).astype("float32")

        def gemm():
            return a @ b
        return gemm
    return None


def measure_size(gemm, *, reps=MIN_REPS, warmup=WARMUP_ITERS, floor_s=MIN_REP_S, clock=time.perf_counter):
    inner = 1
    while inner < MAX_INNER:
        t0 = clock()
        for _ in range(inner):
            gemm()
        if clock() - t0 >= floor_s:
            break
        inner *= 2
    for _ in range(max(WARMUP_ITERS, int(warmup))):
        for _ in range(inner):
            gemm()
    times = []
    for _ in range(max(MIN_REPS, int(reps))):
        t0 = clock()
        for _ in range(inner):
            gemm()
        times.append(clock() - t0)
    median = statistics.median(times)
    return {
        "inner_iters": inner,
        "warmup": max(WARMUP_ITERS, int(warmup)),
        "reps": len(times),
        "elapsed_reps_s": times,
        "elapsed_s": median,
        "per_op_s": median / inner if inner else None,
        "under_floor": median < floor_s,
    }


def run_cpu_gemm(fmt, size=None, backend="torch-cpu", pin=False, ccd="cache", sizes=None,
                sys_root="/sys/devices/system/cpu"):
    if backend not in available_backends() and backend != "numpy-openblas":
        return {
            "status": "wall",
            "coverage_status": "wall",
            "metric": None,
            "wall_reason": f"{backend} is not present in this environment",
            "device_run": False,
        }
    if backend == "numpy-openblas":
        try:
            import numpy  # noqa: F401
        except Exception:
            return {
                "status": "wall",
                "coverage_status": "wall",
                "metric": None,
                "wall_reason": "numpy is not present in this environment",
                "device_run": False,
            }
    if backend not in ("torch-cpu", "numpy-openblas"):
        return {
            "status": "needs-executor",
            "coverage_status": "needs-executor",
            "metric": None,
            "wall_reason": f"{backend} was detected but has no GEMM wrapper yet",
            "device_run": False,
        }

    if backend == "numpy-openblas" and fmt not in (None, "fp32"):
        return {
            "status": "needs-emulation",
            "coverage_status": "needs-emulation",
            "metric": None,
            "wall_reason": f"numpy-openblas lane received format {fmt} and has no {fmt} GEMM path yet",
            "format": fmt,
            "backend": backend,
            "device_run": False,
        }
    chosen = (int(size),) if size else tuple(sizes or sweep_sizes())
    pin_kind = ccd if pin else None
    rows = []
    pin_record = None
    blas = blas_record(backend)
    threads = thread_count(backend)
    clock = None
    with pin_cell(pin_kind, sys_root=sys_root) as pin_record:
        clock_cpus = pin_record.get("cpus") or sorted(_affinity() or [])
        for edge in chosen:
            try:
                gemm = _gemm_fn(backend, edge, fmt)
            except Exception as exc:
                return {
                    "status": "needs-emulation",
                    "coverage_status": "needs-emulation",
                    "metric": None,
                    "wall_reason": f"{type(exc).__name__}: {exc}",
                    "format": fmt,
                    "backend": backend,
                    "device_run": False,
                }
            timed = measure_size(gemm)
            clock = cpu_clocks_mhz(clock_cpus, sys_root=sys_root)
            per_op = timed["per_op_s"] or 0.0
            ops = 2.0 * edge * edge * edge
            metric = ops / per_op / 1e12 if per_op > 0 else None
            status = "noise" if timed["under_floor"] else "ok"
            rows.append({
                "size": edge,
                "status": status,
                "metric": metric,
                "metric_unit": "TFLOP/s",
                "cpu_clock_mhz": clock["mhz"],
                "cpu_clocks": clock,
                **timed,
            })
    noisy = [row for row in rows if row["status"] == "noise"]
    measured = [row for row in rows if row["status"] == "ok"]
    headline = measured[-1] if measured else None
    if noisy and not measured:
        status = "noise"
        coverage = "noise"
    elif noisy:
        status = "suspect"
        coverage = "suspect"
    else:
        status = "ok"
        coverage = "measured"
    return {
        "status": status,
        "coverage_status": coverage,
        "metric": None if headline is None else headline["metric"],
        "metric_unit": "TFLOP/s",
        "elapsed_s": None if headline is None else headline["per_op_s"],
        "backend": backend,
        "format": fmt,
        "compute_dtype": "fp32",
        "sizes": rows,
        "sweep": list(chosen),
        "pin": pin_record,
        "threads": threads,
        "blas": blas,
        "isa": isa_path(),
        "cpu_clock_mhz": None if clock is None else clock["mhz"],
        "cpu_clocks": clock,
        "timing_floor_s": MIN_REP_S,
        "device_run": coverage == "measured",
        "wall_reason": None if coverage == "measured" else (
            "rep stayed under the 50 ms timing floor"),
    }
