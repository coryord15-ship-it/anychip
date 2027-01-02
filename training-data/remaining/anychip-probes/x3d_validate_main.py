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
