"""x3d_placement.py - AnyChip X3D placement layer (STAGING copy).

Implements design (f1) from DESIGNS.md: the registry's single "cpu"
device splits into two pseudo-devices on the Ryzen 9 9900X3D -

    cpu_cache = logical processors 0-11   (V-Cache CCD)
    cpu_freq  = logical processors 12-23  (frequency CCD)

and CPU work is routed by workload shape, per paper test T5
(measured Dec 26, 2026): latency/gather-shaped work runs 1.64x
faster on the cache CCD (48 MB pointer chase 63.5 vs 103.9 ns/step),
while dense GEMM prefers the frequency CCD by ~10% (722.8 vs 656.0
GFLOPS). Unpinned remains the fallback for shapes with no measured
route - never the silent default for measured ones.

This file lives in the probes staging area, NOT in the repo. The
repo copy changes only on Cory's word, like every repo change.

Windows-only (process affinity via kernel32), matching the Joe Link
job environment where placement is applied.
"""
import ctypes

# --- device table ---------------------------------------------------
# Masks come from the SMT layout (12 LPs per CCD, threads interleaved
# per core); the V-Cache side (LPs 0-11) was identified by the T5
# pointer chase itself, not by assumption - L3 enumeration returns
# nothing usable on this stack (measured).
DEVICES = {
    "cpu_cache": {"lps": list(range(0, 12)), "mask": 0x000FFF,
                  "kind": "ccd", "note": "V-Cache CCD (T5 chase winner)"},
    "cpu_freq": {"lps": list(range(12, 24)), "mask": 0xFFF000,
                 "kind": "ccd", "note": "frequency CCD (T5 GEMM winner)"},
}

# --- routing table --------------------------------------------------
# workload shape -> device. Shapes not listed here have no measured
# route and fall back to unpinned.
ROUTES = {
    "pointer_chase": "cpu_cache",   # latency-bound, cache-resident
    "gather": "cpu_cache",          # gather-shaped (Q-tip CPU experts)
    "latency": "cpu_cache",
    "dense_gemm": "cpu_freq",       # dense fp32 GEMM
    "gemm": "cpu_freq",
}


def route(workload_shape):
    """Device name for a workload shape, or None (unpinned fallback)."""
    return ROUTES.get(workload_shape)


def mask_for(device):
    return DEVICES[device]["mask"]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.GetCurrentProcess.restype = ctypes.c_void_p
_k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_k32.SetProcessAffinityMask.restype = ctypes.c_int
_k32.GetProcessAffinityMask.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_size_t)]
_k32.GetProcessAffinityMask.restype = ctypes.c_int


def get_affinity():
    pm, sm = ctypes.c_size_t(0), ctypes.c_size_t(0)
    ok = _k32.GetProcessAffinityMask(_k32.GetCurrentProcess(),
                                     ctypes.byref(pm), ctypes.byref(sm))
    if not ok:
        raise OSError("GetProcessAffinityMask failed")
    return pm.value


def set_affinity(mask):
    prev = get_affinity()
    ok = _k32.SetProcessAffinityMask(_k32.GetCurrentProcess(),
                                     ctypes.c_size_t(mask))
    if not ok:
        raise OSError(f"SetProcessAffinityMask({mask:#x}) failed "
                      f"err={ctypes.get_last_error()}")
    return prev


def place(workload_shape):
    """Pin the current process for a workload shape through the
    routing table. Returns (device, mask, prev_mask); device is None
    when the shape has no measured route (caller runs unpinned)."""
    device = route(workload_shape)
    if device is None:
        return None, None, get_affinity()
    mask = mask_for(device)
    prev = set_affinity(mask)
    return device, mask, prev


def verify(mask):
    """True when the live process affinity equals the given mask."""
    return get_affinity() == mask

# ==== AnyChip card 16: X3D placement validation. T5's A/B repeated
# THROUGH the staging placement layer (x3d_placement.py): the router
# picks the device, the layer pins, the run must reproduce T5's
# hand-pinned winners - chase 63.5 ns/step on cpu_cache, GEMM
# 722.8 GFLOPS on cpu_freq - and each routed run must beat the same
# workload pinned to the other CCD in-session.
import ctypes
import json
import os
import random
import struct
import time

import numpy as np

T5 = {"pointer_chase": {"device": "cpu_cache", "ns_per_step": 63.526,
                        "cross_ns_per_step": 103.933},
      "dense_gemm": {"device": "cpu_freq", "gflops": 722.766,
                     "cross_gflops": 656.001}}
TOL = 0.15
RESULTS = {"job": "anychip-x3d-placement", "legs": [], "errors": []}
STEP = [0]
TOTAL = [4]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=x3dplacement done={STEP[0]} "
          f"total={TOTAL[0]} value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def pointer_chase(steps=2_000_000, mb=48):
    n = (mb * 1024 * 1024) // 4
    nxt = np.arange(n, dtype=np.int32)
    rng = np.random.default_rng(7)
    rng.shuffle(nxt)
    order = np.argsort(nxt)
    chain = np.empty(n, dtype=np.int32)
    chain[order] = np.roll(order, -1)
    cur = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        cur = int(chain[cur])
    dt = time.perf_counter() - t0
    return {"workload": "pointer_chase", "buffer_mb": mb,
            "steps": steps, "total_s": dt,
            "ns_per_step": dt / steps * 1e9, "sink": cur}


def numpy_gemm(reps=10, n=512):
    A = np.random.default_rng(3).standard_normal((n, n)).astype(np.float32)
    B = np.random.default_rng(4).standard_normal((n, n)).astype(np.float32)
    C = A @ B
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        C = A @ B
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return {"workload": "numpy_fp32_gemm", "n": n, "best_s": best,
            "gflops": 2 * n ** 3 / best / 1e9, "sink": float(C[0, 0])}


def run_pinned(mask, fn):
    prev = set_affinity(mask)
    try:
        assert verify(mask), f"affinity verify failed for {mask:#x}"
        return fn()
    finally:
        set_affinity(prev)


def main():
    print("ANYCHIP CARD 16 - X3D PLACEMENT VALIDATION", flush=True)
    orig = get_affinity()
    RESULTS["original_mask"] = orig
    print(f"ORIGINAL_MASK {orig:#x} routes={ROUTES}", flush=True)
    ok_all = True
    try:
        # --- pointer chase, routed ---
        device, mask, prev = place("pointer_chase")
        assert device == "cpu_cache" and verify(mask)
        routed = pointer_chase()
        set_affinity(prev)
        cross = run_pinned(mask_for("cpu_freq"), pointer_chase)
        leg = {"workload": "pointer_chase", "routed_device": device,
               "routed_ns_per_step": routed["ns_per_step"],
               "cross_ns_per_step": cross["ns_per_step"],
               "t5_ns_per_step": T5["pointer_chase"]["ns_per_step"],
               "within_tol": abs(routed["ns_per_step"]
                                 / T5["pointer_chase"]["ns_per_step"]
                                 - 1) <= TOL,
               "beats_cross": routed["ns_per_step"]
               < cross["ns_per_step"]}
        leg["pass"] = leg["within_tol"] and leg["beats_cross"]
        ok_all &= leg["pass"]
        RESULTS["legs"].append(leg)
        result_line("leg", leg)
        progress("chase-routed")
        # --- dense GEMM, routed ---
        device, mask, prev = place("dense_gemm")
        assert device == "cpu_freq" and verify(mask)
        routed = numpy_gemm()
        set_affinity(prev)
        cross = run_pinned(mask_for("cpu_cache"), numpy_gemm)
        leg = {"workload": "dense_gemm", "routed_device": device,
               "routed_gflops": routed["gflops"],
               "cross_gflops": cross["gflops"],
               "t5_gflops": T5["dense_gemm"]["gflops"],
               "within_tol": abs(routed["gflops"]
                                 / T5["dense_gemm"]["gflops"]
                                 - 1) <= TOL,
               "beats_cross": routed["gflops"] > cross["gflops"]}
        leg["pass"] = leg["within_tol"] and leg["beats_cross"]
        ok_all &= leg["pass"]
        RESULTS["legs"].append(leg)
        result_line("leg", leg)
        progress("gemm-routed")
        # --- unmeasured shape falls back unpinned ---
        device, mask, prev = place("some_unmeasured_shape")
        leg = {"workload": "fallback_check", "routed_device": device,
               "mask_unchanged": get_affinity() == orig,
               "pass": device is None and get_affinity() == orig}
        ok_all &= leg["pass"]
        RESULTS["legs"].append(leg)
        result_line("leg", leg)
        progress("fallback")
    except Exception as exc:
        RESULTS["errors"].append(f"{type(exc).__name__}: {exc}")
        result_line("error", {"error": RESULTS["errors"][-1]})
    finally:
        try:
            set_affinity(orig)
        except Exception:
            pass
        RESULTS["restored_mask_ok"] = (get_affinity() == orig)
    RESULTS["verdict"] = "PASS" if ok_all else "FAIL"
    result_line("verdict", {"verdict": RESULTS["verdict"]})
    progress("verdict")
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-x3dplacement.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-X3D-PLACEMENT DONE (status=done) ===", flush=True)


main()
