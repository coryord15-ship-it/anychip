# ==== AnyChip paper test T5: X3D affinity A/B (CPU job on the PC).
# Enumerate L3 cache domains via GetLogicalProcessorInformationEx,
# label each by its reported L3 size (the V-Cache CCD reports the big
# L3), then run three workloads under process affinity pinned to each
# domain and unpinned: (a) stdlib fp64 dot (single thread, batch 1's
# anchor shape), (b) a true pointer chase over a 48 MB buffer (single
# thread; the working set fits the big L3, not the small one),
# (c) numpy fp32 GEMM (multi-threaded; BLAS threads may not follow
# process affinity exactly - reported with that caveat).
import ctypes
import json
import math
import os
import random
import struct
import time

import numpy as np

RESULTS = {"job": "anychip-t-x3d-affinity", "l3_domains": [],
           "phases": [], "errors": []}

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.GetCurrentProcess.restype = ctypes.c_void_p
k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
k32.SetProcessAffinityMask.restype = ctypes.c_int
k32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p,
                                       ctypes.POINTER(ctypes.c_size_t),
                                       ctypes.POINTER(ctypes.c_size_t)]
k32.GetProcessAffinityMask.restype = ctypes.c_int
k32.GetLogicalProcessorInformationEx.argtypes = [
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
k32.GetLogicalProcessorInformationEx.restype = ctypes.c_int


def l3_domains():
    """Best-effort L3 enumeration. On this stack the call returns a
    single zeroed 48-byte entry (measured Dec 26 diag), so this is
    expected to yield nothing; the CCD split is then taken from the
    SMT layout and the V-Cache side is identified by the pointer
    chase measurement itself."""
    RelationCache = 3
    size = ctypes.c_ulong(0)
    k32.GetLogicalProcessorInformationEx(RelationCache, None,
                                         ctypes.byref(size))
    buf = ctypes.create_string_buffer(size.value)
    ok = k32.GetLogicalProcessorInformationEx(RelationCache, buf,
                                              ctypes.byref(size))
    if not ok:
        raise OSError("GetLogicalProcessorInformationEx failed")
    domains = {}
    off = 0
    data = buf.raw
    while off < size.value:
        rel, sz = struct.unpack_from("<II", data, off)
        if sz == 0:
            break
        if rel == RelationCache:
            level = data[off + 8]
            cache_size = struct.unpack_from("<I", data, off + 12)[0]
            group_count = struct.unpack_from("<H", data, off + 20)[0]
            if level == 3 and group_count >= 1:
                mask = struct.unpack_from("<Q", data, off + 24)[0]
                if mask:
                    domains[mask] = cache_size
        off += sz
    return [{"mask": m, "l3_bytes": s} for m, s in sorted(domains.items())]


def get_affinity():
    pm, sm = ctypes.c_size_t(0), ctypes.c_size_t(0)
    ok = k32.GetProcessAffinityMask(k32.GetCurrentProcess(),
                                    ctypes.byref(pm), ctypes.byref(sm))
    if not ok:
        raise OSError("GetProcessAffinityMask failed")
    return pm.value


def set_affinity(mask):
    prev = get_affinity()
    ok = k32.SetProcessAffinityMask(k32.GetCurrentProcess(),
                                    ctypes.c_size_t(mask))
    if not ok:
        raise OSError(f"SetProcessAffinityMask({mask:#x}) failed "
                      f"err={ctypes.get_last_error()}")
    return prev


def stdlib_dot(reps=6, n=1 << 20):
    rng = random.Random(4242)
    a = [rng.gauss(0, 1) for _ in range(n)]
    w = [rng.gauss(0, 1) for _ in range(n)]
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        s = 0.0
        for i in range(n):
            s += a[i] * w[i]
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return {"workload": "stdlib_fp64_dot", "n": n, "best_s": best,
            "melem_s": n / best / 1e6}


def pointer_chase(steps=2_000_000, mb=48):
    n = (mb * 1024 * 1024) // 4
    nxt = np.arange(n, dtype=np.int32)
    rng = np.random.default_rng(7)
    rng.shuffle(nxt)
    # build a single cycle through a shuffled order (chase visits all)
    order = np.argsort(nxt)
    chain = np.empty(n, dtype=np.int32)
    chain[order] = np.roll(order, -1)
    cur = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        cur = int(chain[cur])
    dt = time.perf_counter() - t0
    return {"workload": "pointer_chase", "buffer_mb": mb, "steps": steps,
            "total_s": dt, "ns_per_step": dt / steps * 1e9, "sink": cur}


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


def main():
    print("ANYCHIP T5 - X3D AFFINITY A/B", flush=True)
    full_mask = (1 << (os.cpu_count() or 24)) - 1
    phases = []
    try:
        domains = l3_domains()
        RESULTS["l3_domains"] = domains
        print("L3 DOMAINS " + json.dumps(domains), flush=True)
        for d in domains:
            phases.append((f"l3_{d['l3_bytes'] // (1024 * 1024)}MB_mask_"
                           f"{d['mask']:#x}", d["mask"]))
    except Exception as exc:
        RESULTS["errors"].append(f"l3 enum: {type(exc).__name__}: {exc}")
        print(f"L3 ENUM FAILED: {exc}; falling back to CCD masks",
              flush=True)
    if not phases:
        # SMT layout: logical processors 0-11 = CCD0 (cores 0-5 x2
        # threads), 12-23 = CCD1. Which one carries the 3D V-Cache is
        # decided by the 48 MB pointer chase below, not assumed.
        n = os.cpu_count() or 24
        half = n // 2
        phases = [("ccd_first12", (1 << half) - 1),
                  ("ccd_last12", full_mask ^ ((1 << half) - 1))]
        RESULTS["mask_basis"] = ("L3 enumeration empty on this stack; "
                                 "CCD masks from SMT layout, V-Cache "
                                 "side identified by pointer chase")
    phases.append(("unpinned_full", full_mask))
    total = len(phases)
    for i, (label, mask) in enumerate(phases, 1):
        rec = {"phase": label, "mask": mask}
        try:
            prev = set_affinity(mask)
            time.sleep(0.2)
            rec["stdlib_dot"] = stdlib_dot()
            rec["pointer_chase"] = pointer_chase()
            rec["numpy_gemm"] = numpy_gemm()
            set_affinity(prev)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            RESULTS["errors"].append(f"{label}: {rec['error']}")
        RESULTS["phases"].append(rec)
        print("RESULT " + json.dumps({"kind": "phase", **rec}),
              flush=True)
        print(f"PROGRESS label=x3d done={i} total={total} value={label}",
              flush=True)
    ccd = [p for p in RESULTS["phases"]
           if p["phase"].startswith("ccd_") and "pointer_chase" in p]
    if len(ccd) == 2:
        a, b = ccd
        na = a["pointer_chase"]["ns_per_step"]
        nb = b["pointer_chase"]["ns_per_step"]
        fast, slow = (a, b) if na < nb else (b, a)
        ratio = slow["pointer_chase"]["ns_per_step"] / max(
            fast["pointer_chase"]["ns_per_step"], 1e-9)
        RESULTS["vcache_identification"] = {
            "method": "48 MB pointer chase (fits 96 MB L3, not 32 MB)",
            "faster_phase": fast["phase"], "ns_ratio_slow_over_fast": ratio,
            "verdict": ("faster phase is the likely V-Cache CCD"
                        if ratio >= 1.2 else
                        "no clear cache signal (ratio < 1.2)")}
        print("VCACHE_ID " + json.dumps(RESULTS["vcache_identification"]),
              flush=True)
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-x3d.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-T-X3D-AFFINITY DONE (status=done) ===", flush=True)


main()
