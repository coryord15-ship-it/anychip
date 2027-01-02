# combined-grid-cache.py -- Cory's combined run, Nov 28 2026:
# the #16604 kernel-selection retest (Nigel exact-grid protocol)
# and the Infinity Cache dimension, ONE job, current stack.
#
# Part A: NN FP16 in/out, FP32 compute, N=K=4096, signed inputs
# (+/-1/128, Nigel's scheme), M in {320,512,640,768,896,1024,
# 2048}. Per shape: solution sweep (zeros, speed only) -> best;
# paired timing default-vs-best on signed inputs; correctness:
# raw uint16 mismatches, nonzero-only mismatches, both vs a
# CPU FP32 reference (max abs diff). Seeds + hashes recorded.
# Part B: footprint sweep at M=1024, N=K in {1024,2048,4096,
# 6144,8192} (footprints ~6/16/48/96/160 MB, crossing the 8 MB
# L2 and 64 MB Infinity Cache lines): default vs Part A's best
# solution at the 4096 shape. Plus a 4-point copy-bandwidth
# anchor (4/32/48/256 MB) for same-session comparability.
import ctypes
import glob
import hashlib
import json
import os
import site
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SEED = 20261128


def say(m=""):
    print(m, flush=True)


# ---------- rocblas discovery (project's proven pattern) ----------
def discover():
    roots = []
    try:
        roots += site.getsitepackages()
    except Exception:
        pass
    bin_dirs, rocblas_dir = [], None
    for r in roots:
        if not r or not os.path.isdir(r):
            continue
        for hit in glob.glob(os.path.join(r, "**", "rocblas.dll"),
                             recursive=True):
            rocblas_dir = os.path.dirname(hit)
            break
        for hit in glob.glob(os.path.join(r, "_rocm_sdk*", "bin")):
            if os.path.isdir(hit):
                bin_dirs.append(hit)
        for hit in glob.glob(os.path.join(r, "**", "amdhip64*.dll"),
                             recursive=True):
            bin_dirs.append(os.path.dirname(hit))
    if rocblas_dir:
        bin_dirs.append(rocblas_dir)
    for d in dict.fromkeys(bin_dirs):
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
    return rocblas_dir


ROCBLAS_DIR = discover()
import numpy as np
import torch

OP_NONE, F16_R, F32_R = 111, 150, 151
ALGO_STD, ALGO_IDX = 0, 1

say("COMBINED GRID RUN, CACHE DEFEATED (cold) -- gfx1201")
say(f"seed: {SEED}")
say(f"torch: {torch.__version__}  hip: {torch.version.hip}")
say(f"device: {torch.cuda.get_device_name(0)}  "
    f"arch: {torch.cuda.get_device_properties(0).gcnArchName}")
dll_path = os.path.join(ROCBLAS_DIR, "rocblas.dll")
h = hashlib.sha256()
with open(dll_path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
say(f"rocblas.dll: {dll_path}")
say(f"rocblas.dll sha256: {h.hexdigest()}")
with open(os.path.abspath(__file__), "rb") as f:
    say(f"script sha256: "
        f"{hashlib.sha256(f.read()).hexdigest()}")

lib = ctypes.CDLL(dll_path)
tl = os.path.join(ROCBLAS_DIR, "rocblas", "library")
if os.path.isdir(tl):
    os.environ.setdefault("ROCBLAS_TENSILE_LIBPATH", tl)
lib.rocblas_create_handle.restype = ctypes.c_int
lib.rocblas_create_handle.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.rocblas_set_stream.restype = ctypes.c_int
lib.rocblas_set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.rocblas_gemm_ex.restype = ctypes.c_int
lib.rocblas_gemm_ex.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
lib.rocblas_gemm_ex_get_solutions.restype = ctypes.c_int
lib.rocblas_gemm_ex_get_solutions.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_uint,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]

handle = ctypes.c_void_p()
assert lib.rocblas_create_handle(ctypes.byref(handle)) == 0
stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
lib.rocblas_set_stream(handle, stream)
alpha = ctypes.c_float(1.0)
beta = ctypes.c_float(0.0)
pa = ctypes.cast(ctypes.byref(alpha), ctypes.c_void_p)
pb = ctypes.cast(ctypes.byref(beta), ctypes.c_void_p)


def gemm(A, B, C, m, n, k, algo, sol):
    return lib.rocblas_gemm_ex(
        handle, OP_NONE, OP_NONE, m, n, k, pa,
        ctypes.c_void_p(A.data_ptr()), F16_R, m,
        ctypes.c_void_p(B.data_ptr()), F16_R, k, pb,
        ctypes.c_void_p(C.data_ptr()), F16_R, m,
        ctypes.c_void_p(C.data_ptr()), F16_R, m,
        F32_R, algo, sol, 0)


def solutions(m, n, k, A, B, C):
    cnt = ctypes.c_int(0)
    core = (handle, OP_NONE, OP_NONE, m, n, k, pa,
            ctypes.c_void_p(A.data_ptr()), F16_R, m,
            ctypes.c_void_p(B.data_ptr()), F16_R, k, pb,
            ctypes.c_void_p(C.data_ptr()), F16_R, m,
            ctypes.c_void_p(C.data_ptr()), F16_R, m,
            F32_R, ALGO_IDX, 0)
    lib.rocblas_gemm_ex_get_solutions(
        *core, None, ctypes.byref(cnt))
    if cnt.value <= 0:
        return []
    arr = (ctypes.c_int * cnt.value)()
    lib.rocblas_gemm_ex_get_solutions(
        *core, arr, ctypes.byref(cnt))
    return list(arr)


def time_calls(fn, calls=3):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(calls):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / calls


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def signed_pair(m, k, n, seed):
    """Nigel's inputs: A (m x k) and B (k x n) with entries
    +/-1/128, generated on CPU from the seed so the FP32
    reference uses the identical numbers."""
    rng = np.random.default_rng(seed)
    a = (rng.integers(0, 2, size=(m, k), dtype=np.int8) * 2 - 1)
    b = (rng.integers(0, 2, size=(k, n), dtype=np.int8) * 2 - 1)
    a_f = (a.astype(np.float32) / 128.0)
    b_f = (b.astype(np.float32) / 128.0)
    return a_f, b_f


def sweep_best(m, n, k):
    A = torch.zeros(m * k, dtype=torch.float16, device="cuda")
    B = torch.zeros(k * n, dtype=torch.float16, device="cuda")
    C = torch.zeros(m * n, dtype=torch.float16, device="cuda")
    for _ in range(10):
        gemm(A, B, C, m, n, k, ALGO_STD, 0)
    torch.cuda.synchronize()
    sols = solutions(m, n, k, A, B, C)
    if len(set(sols)) < 2:
        say(f"  !! WARNING: degenerate solution list for "
            f"{m}x{n}x{k}: {sols[:5]}")
    else:
        say(f"  solutions for {m}x{n}x{k}: {len(sols)}, "
            f"first ids {sols[:5]}")
    best_sol, best_t = -1, None
    for sol in sols:
        try:
            t = time_calls(lambda: gemm(A, B, C, m, n, k,
                                        ALGO_IDX, sol), calls=3)
        except Exception:
            continue
        if best_t is None or t < best_t:
            best_t, best_sol = t, sol
    del A, B, C
    torch.cuda.empty_cache()
    return best_sol, len(sols)


# clock warmup
W = 4096
WA = torch.zeros(W * W, dtype=torch.float16, device="cuda")
WB = torch.zeros(W * W, dtype=torch.float16, device="cuda")
WC = torch.zeros(W * W, dtype=torch.float16, device="cuda")
for _ in range(60):
    gemm(WA, WB, WC, W, W, W, ALGO_STD, 0)
torch.cuda.synchronize()
del WA, WB, WC
torch.cuda.empty_cache()

# ---- cache defeat: there is no switch that turns the Infinity
# Cache off, so every timed call is preceded by an eviction pass
# (768 MB of copy traffic through a 64 MB cache) -- the operands
# start in DRAM every time, as if the cache were not there.
EV_N = int(192e6 // 4)
EV_A = torch.empty(EV_N, device="cuda", dtype=torch.float32)
EV_B = torch.empty(EV_N, device="cuda", dtype=torch.float32)


def evict():
    EV_B.copy_(EV_A)
    EV_A.copy_(EV_B)


def time_one_cold(fn):
    evict()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e)

results = {"seed": SEED, "partA": [], "partB": []}

say("")
say("=" * 68)
say("PART A -- exact grid, COLD: default pick vs best candidate")
say("=" * 68)
best_sol_4096 = None
for m in (320, 512, 640, 768, 896, 1024, 2048):
    n = k = 4096
    best_sol, nsol = sweep_best(m, n, k)
    if m == 1024:
        best_sol_4096 = best_sol
    a_f, b_f = signed_pair(m, k, n, SEED + m)
    A = torch.from_numpy(a_f).to("cuda").half()
    B = torch.from_numpy(b_f).to("cuda").half()
    C1 = torch.zeros(m * n, dtype=torch.float16, device="cuda")
    C2 = torch.zeros(m * n, dtype=torch.float16, device="cuda")
    # rocBLAS reads column-major: feed it the F-order flattening
    # so the GPU computes exactly a_f @ b_f, and read C back the
    # same way. (C1-vs-C2 compares are layout-independent; the
    # CPU-reference check is not.)
    A1 = A.t().reshape(-1).contiguous()
    B1 = B.t().reshape(-1).contiguous()
    # COLD paired timing: cache evicted before every single
    # call, alternating order, 11 singles per arm, median.
    td, tb = [], []
    for i in range(11):
        if i % 2 == 0:
            td.append(time_one_cold(
                lambda: gemm(A1, B1, C1, m, n, k, ALGO_STD, 0)))
            tb.append(time_one_cold(
                lambda: gemm(A1, B1, C2, m, n, k,
                             ALGO_IDX, best_sol)))
        else:
            tb.append(time_one_cold(
                lambda: gemm(A1, B1, C2, m, n, k,
                             ALGO_IDX, best_sol)))
            td.append(time_one_cold(
                lambda: gemm(A1, B1, C1, m, n, k, ALGO_STD, 0)))
    t_def, t_best = median(td), median(tb)
    # correctness on the signed inputs
    gemm(A1, B1, C1, m, n, k, ALGO_STD, 0)
    gemm(A1, B1, C2, m, n, k, ALGO_IDX, best_sol)
    torch.cuda.synchronize()
    c1 = C1.cpu().numpy()
    c2 = C2.cpu().numpy()
    u1 = c1.view(np.uint16)
    u2 = c2.view(np.uint16)
    raw_mismatch = int(np.count_nonzero(u1 != u2))
    nz = (c1 != 0) | (c2 != 0)
    nz_mismatch = int(np.count_nonzero((u1 != u2) & nz))
    ref = a_f @ b_f  # CPU FP32 reference, identical inputs
    d1 = float(np.max(np.abs(
        c1.reshape(m, n, order="F").astype(np.float32) - ref)))
    d2 = float(np.max(np.abs(
        c2.reshape(m, n, order="F").astype(np.float32) - ref)))
    flops = 2.0 * m * n * k
    row = {"m": m, "nsol": nsol, "best_sol": best_sol,
           "def_tflops": round(flops / (t_def / 1e3) / 1e12, 1),
           "best_tflops": round(flops / (t_best / 1e3) / 1e12, 1),
           "ratio": round(t_def / t_best, 2),
           "raw_mismatch": raw_mismatch,
           "nz_mismatch": nz_mismatch,
           "ref_maxdiff_def": d1, "ref_maxdiff_best": d2}
    results["partA"].append(row)
    say(f"M={m:>5}: default {row['def_tflops']:>6} TF | best "
        f"{row['best_tflops']:>6} TF (sol {best_sol}) | "
        f"ratio {row['ratio']}x | raw mismatch {raw_mismatch} | "
        f"nonzero-only {nz_mismatch} | ref maxdiff "
        f"{d1:.2e}/{d2:.2e}")
    del A, B, C1, C2, A1, B1
    torch.cuda.empty_cache()

say("")
say("=" * 68)
say("PART B -- footprint sweep: the same fight across the")
say("cache lines (M=1024; best = Part A sol at 4096)")
say("=" * 68)
for nk in (1024, 2048, 4096, 6144, 8192):
    m, n, k = 1024, nk, nk
    foot_mb = (m * k + k * n + m * n) * 2 / 1e6
    A = torch.randn(m * k, dtype=torch.float16, device="cuda")
    B = torch.randn(k * n, dtype=torch.float16, device="cuda")
    C1 = torch.zeros(m * n, dtype=torch.float16, device="cuda")
    C2 = torch.zeros(m * n, dtype=torch.float16, device="cuda")
    for _ in range(5):
        gemm(A, B, C1, m, n, k, ALGO_STD, 0)
        gemm(A, B, C2, m, n, k, ALGO_IDX, best_sol_4096)
    torch.cuda.synchronize()
    td = median([time_one_cold(lambda: gemm(
        A, B, C1, m, n, k, ALGO_STD, 0)) for _ in range(7)])
    tb = median([time_one_cold(lambda: gemm(
        A, B, C2, m, n, k, ALGO_IDX, best_sol_4096))
        for _ in range(7)])
    flops = 2.0 * m * n * k
    row = {"nk": nk, "footprint_mb": round(foot_mb, 1),
           "def_tflops": round(flops / (td / 1e3) / 1e12, 1),
           "best_tflops": round(flops / (tb / 1e3) / 1e12, 1),
           "ratio": round(td / tb, 2)}
    results["partB"].append(row)
    say(f"N=K={nk:>5}: footprint {foot_mb:>6.1f} MB | default "
        f"{row['def_tflops']:>6} TF | best {row['best_tflops']:>6} "
        f"TF | ratio {row['ratio']}x")
    del A, B, C1, C2
    torch.cuda.empty_cache()

say("")
say("=== copy-bandwidth anchor, COLD (evicted before every rep;"
    " the hot 4 MB point was ~2,100 GB/s) ===")
for mb in (4, 32, 48, 256):
    n_ = int(mb * 1e6 // 4)
    a = torch.randn(n_, device="cuda", dtype=torch.float32)
    b = torch.empty(n_, device="cuda", dtype=torch.float32)
    t = median([time_one_cold(lambda: b.copy_(a))
                for _ in range(7)])
    say(f"  {mb:>4} MB buffer: {(2.0 * n_ * 4) / (t / 1e3) / 1e9:7.1f}"
        f" GB/s")
    del a, b
torch.cuda.empty_cache()

say("")
say("RESULTS JSON:")
say(json.dumps(results))
say("COMBINED COLD DONE")
