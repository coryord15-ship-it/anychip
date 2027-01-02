"""CPU GEMM lane: torch CPU, numpy/OpenBLAS, and oneDNN when present."""
from __future__ import annotations

import os
import time
from pathlib import Path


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


def x3d_ccd_cpus(sys_root="/sys/devices/system/cpu"):
    """Return CPUs that share the largest L3, the X3D cache CCD when present."""
    best = []
    best_size = -1
    root = Path(sys_root)
    if not root.is_dir():
        return []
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
        cpus = _parse_cpu_list(shared.read_text(encoding="utf-8").strip())
        if size > best_size:
            best_size = size
            best = cpus
    return best


def _parse_cpu_list(text):
    cpus = []
    for part in text.split(","):
        if "-" in part:
            start, end = part.split("-", 1)
            cpus.extend(range(int(start), int(end) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def pin_ccd(enabled):
    if not enabled:
        return {"pinned": False, "cpus": None, "reason": "CCD pinning not requested"}
    cpus = x3d_ccd_cpus()
    if not cpus:
        return {"pinned": False, "cpus": [], "reason": "no L3 CCD topology found"}
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpus))
    return {"pinned": True, "cpus": cpus, "reason": None}


def run_cpu_gemm(fmt, size=32, backend="torch-cpu", pin=False):
    pin_record = pin_ccd(pin)
    if backend not in available_backends() and backend != "numpy-openblas":
        return {
            "status": "wall",
            "coverage_status": "wall",
            "metric": None,
            "wall_reason": f"{backend} is not present in this environment",
            "pin": pin_record,
            "device_run": False,
        }
    t0 = time.perf_counter()
    if backend == "torch-cpu":
        import torch
        a = torch.randn(size, size, dtype=torch.float32)
        b = torch.randn(size, size, dtype=torch.float32)
        torch.matmul(a, b)
    elif backend == "numpy-openblas":
        try:
            import numpy as np
        except Exception:
            return {
                "status": "wall",
                "coverage_status": "wall",
                "metric": None,
                "wall_reason": "numpy is not present in this environment",
                "pin": pin_record,
                "device_run": False,
            }
        a = np.random.randn(size, size).astype("float32")
        b = np.random.randn(size, size).astype("float32")
        a @ b
    else:
        return {
            "status": "needs-executor",
            "coverage_status": "needs-executor",
            "metric": None,
            "wall_reason": f"{backend} was detected but has no GEMM wrapper yet",
            "pin": pin_record,
            "device_run": False,
        }
    elapsed = time.perf_counter() - t0
    ops = 2.0 * size * size * size
    return {
        "status": "ok",
        "coverage_status": "measured",
        "metric": ops / elapsed / 1e12 if elapsed > 0 else None,
        "metric_unit": "TFLOP/s",
        "elapsed_s": elapsed,
        "backend": backend,
        "format": fmt,
        "pin": pin_record,
        "device_run": True,
        "wall_reason": None,
    }
