# combined-crsm-grid.py -- Cory's test as he actually specified
# it, Nov 28 2026: the #16604 kernel-pick exact grid and the
# CRSM cache-resident semantic memory running as ONE MIXED
# WORKLOAD -- not isolated phases.
#
# Conditions:
#   1. BASELINE (CRSM inactive): exact grid, N=K=4096, M in
#      {640,768,896,1024,2048}, default pick vs best candidate
#      (per-shape sweep), paired timing, correctness at 1024.
#   2. MIXED (CRSM active): the prototype v1 CSR hot tier
#      (200k concepts / ~479k meanings / ~3.83M edges, 36.1 MB,
#      built exactly as job-032) sits resident on the GPU and
#      resolver bursts are interleaved between every timed GEMM
#      call -- same stream, same timing windows, one cache.
#   3. CONCURRENT window: GEMM loop on the main stream while
#      the resolver runs continuously on a second stream;
#      both throughputs measured over the same wall window.
# Resolver throughput is measured alone and under GEMM load.
# rocblas plumbing and Nigel's signed-input scheme are reused
# from combined-grid-cache.py (fixed get_solutions version);
# the CSR store/resolver are reused from job-032-crsm-prototype.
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

say("COMBINED MIXED RUN: #16604 GRID + CRSM -- gfx1201")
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


# ---------- CRSM prototype v1 (from job-032, verbatim logic) ----
EDGES_PER_MEANING = 8
CTX = 4


def build_store(n_concepts, rng, device):
    counts = rng.choice([1, 2, 3, 4], size=n_concepts,
                        p=[0.2, 0.35, 0.3, 0.15]).astype(np.int64)
    m_off = np.zeros(n_concepts + 1, dtype=np.int64)
    np.cumsum(counts, out=m_off[1:])
    n_meanings = int(m_off[-1])
    e_off = np.arange(0, (n_meanings + 1) * EDGES_PER_MEANING,
                      EDGES_PER_MEANING, dtype=np.int64)
    n_edges = n_meanings * EDGES_PER_MEANING
    ranks = rng.permutation(n_concepts).astype(np.int64)
    rank_of = np.empty(n_concepts, dtype=np.int64)
    rank_of[ranks] = np.arange(n_concepts)
    draws = rng.zipf(1.15, size=n_edges).astype(np.int64) - 1
    targets = ranks[draws % n_concepts].astype(np.int32)
    weights = (0.25 + rng.random(n_edges)).astype(np.float32)
    store = {
        "m_off": torch.from_numpy(m_off).to(device),
        "e_off": torch.from_numpy(e_off).to(device),
        "target": torch.from_numpy(targets).to(device),
        "weight": torch.from_numpy(weights).to(device),
        "n_concepts": n_concepts,
        "n_meanings": n_meanings,
        "n_edges": n_edges,
        "np": {"m_off": m_off, "e_off": e_off, "target": targets,
               "weight": weights},
    }
    store["hot_bytes"] = int(sum(store[k].nbytes
                                 for k in ("m_off", "e_off", "target",
                                           "weight")))
    return store


def make_queries(store, n_q, rng):
    npd = store["np"]
    roots = rng.integers(0, store["n_concepts"],
                         size=n_q).astype(np.int64)
    ctx = np.empty((n_q, CTX), dtype=np.int32)
    for i, r in enumerate(roots):
        ms = npd["m_off"][r]
        me = npd["m_off"][r + 1]
        m = int(rng.integers(ms, me))
        es, ee = npd["e_off"][m], npd["e_off"][m + 1]
        near = npd["target"][es:ee]
        ctx[i, 0] = near[rng.integers(0, len(near))]
        ctx[i, 1] = near[rng.integers(0, len(near))]
        ctx[i, 2] = rng.integers(0, 4096)
        ctx[i, 3] = rng.integers(0, store["n_concepts"])
    return roots, ctx


def expand(off, idx):
    starts = off[idx]
    ends = off[idx + 1]
    counts = (ends - starts)
    total = int(counts.sum().item())
    slot = torch.repeat_interleave(
        torch.arange(len(idx), device=off.device), counts)
    base = torch.repeat_interleave(starts, counts)
    within = torch.arange(total, device=off.device) - torch.repeat_interleave(
        torch.cumsum(counts, 0) - counts, counts)
    return base + within, slot


def resolve(store, roots_t, ctx_t):
    dev = roots_t.device
    q = roots_t.shape[0]
    m_pos, m_slot = expand(store["m_off"], roots_t)
    e_pos, e_slot = expand(store["e_off"], m_pos)
    t = store["target"][e_pos].long()
    w = store["weight"][e_pos]
    ctx_e = ctx_t[m_slot[e_slot]]
    match = (t.unsqueeze(1) == ctx_e).any(1)
    m_score = torch.zeros(m_pos.shape[0], device=dev,
                          dtype=torch.float32)
    m_score.index_add_(0, e_slot, w * match.float())
    best_score = torch.full((q,), -1.0, device=dev,
                            dtype=torch.float32)
    best_score.scatter_reduce_(0, m_slot, m_score, reduce="amax",
                               include_self=True)
    is_best = m_score == best_score[m_slot]
    cand = torch.where(is_best, m_pos,
                       torch.full_like(m_pos, store["n_meanings"]))
    best_m = torch.full((q,), store["n_meanings"], device=dev,
                        dtype=torch.int64)
    best_m.scatter_reduce_(0, m_slot, cand, reduce="amin",
                           include_self=True)
    return best_m, best_score


def reference(npd, roots, ctx):
    out_m, out_s = [], []
    for i, r in enumerate(roots):
        best_m, best_s = -1, -1.0
        for m in range(npd["m_off"][r], npd["m_off"][r + 1]):
            s = 0.0
            for e in range(npd["e_off"][m], npd["e_off"][m + 1]):
                if npd["target"][e] in ctx[i]:
                    s += float(npd["weight"][e])
            if s > best_s:
                best_m, best_s = m, s
        out_m.append(best_m)
        out_s.append(best_s)
    return np.array(out_m), np.array(out_s, dtype=np.float32)


# ---------- shared grid machinery --------------------------------
def paired_timing(A1, B1, C1, C2, m, n, k, best_sol, pre=None):
    """11 alternating pairs, one event-timed call each. If pre is
    given it runs (same stream) before every timed call -- the
    mixed condition's resolver bursts live there, inside the
    same timing window, fighting for the same cache."""
    for _ in range(5):
        gemm(A1, B1, C1, m, n, k, ALGO_STD, 0)
        gemm(A1, B1, C2, m, n, k, ALGO_IDX, best_sol)
    torch.cuda.synchronize()
    td, tb, pairs = [], [], []
    for i in range(11):
        if i % 2 == 0:
            order = [(ALGO_STD, 0, C1, "d"),
                     (ALGO_IDX, best_sol, C2, "b")]
        else:
            order = [(ALGO_IDX, best_sol, C2, "b"),
                     (ALGO_STD, 0, C1, "d")]
        for algo, sol, C, tag in order:
            if pre is not None:
                pre()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            gemm(A1, B1, C, m, n, k, algo, sol)
            e.record()
            pairs.append((tag, s, e))
    torch.cuda.synchronize()
    for tag, s, e in pairs:
        (td if tag == "d" else tb).append(s.elapsed_time(e))
    return median(td), median(tb)


def grid_row(m, best_sol, pre=None):
    n = k = 4096
    a_f, b_f = signed_pair(m, k, n, SEED + m)
    A = torch.from_numpy(a_f).to("cuda").half()
    B = torch.from_numpy(b_f).to("cuda").half()
    C1 = torch.zeros(m * n, dtype=torch.float16, device="cuda")
    C2 = torch.zeros(m * n, dtype=torch.float16, device="cuda")
    A1 = A.t().reshape(-1).contiguous()
    B1 = B.t().reshape(-1).contiguous()
    t_def, t_best = paired_timing(A1, B1, C1, C2, m, n, k,
                                  best_sol, pre=pre)
    flops = 2.0 * m * n * k
    row = {"m": m, "best_sol": best_sol,
           "def_tflops": round(flops / (t_def / 1e3) / 1e12, 1),
           "best_tflops": round(flops / (t_best / 1e3) / 1e12, 1),
           "ratio": round(t_def / t_best, 2)}
    del A, B, C1, C2, A1, B1
    torch.cuda.empty_cache()
    return row


def correctness_1024(best_sol, pre=None):
    m, n, k = 1024, 4096, 4096
    a_f, b_f = signed_pair(m, k, n, SEED + m)
    A = torch.from_numpy(a_f).to("cuda").half()
    B = torch.from_numpy(b_f).to("cuda").half()
    C1 = torch.zeros(m * n, dtype=torch.float16, device="cuda")
    C2 = torch.zeros(m * n, dtype=torch.float16, device="cuda")
    A1 = A.t().reshape(-1).contiguous()
    B1 = B.t().reshape(-1).contiguous()
    if pre is not None:
        pre()
    gemm(A1, B1, C1, m, n, k, ALGO_STD, 0)
    if pre is not None:
        pre()
    gemm(A1, B1, C2, m, n, k, ALGO_IDX, best_sol)
    torch.cuda.synchronize()
    c1 = C1.cpu().numpy()
    c2 = C2.cpu().numpy()
    u1 = c1.view(np.uint16)
    u2 = c2.view(np.uint16)
    raw_mismatch = int(np.count_nonzero(u1 != u2))
    nz = (c1 != 0) | (c2 != 0)
    nz_mismatch = int(np.count_nonzero((u1 != u2) & nz))
    ref = a_f @ b_f
    d1 = float(np.max(np.abs(
        c1.reshape(m, n, order="F").astype(np.float32) - ref)))
    d2 = float(np.max(np.abs(
        c2.reshape(m, n, order="F").astype(np.float32) - ref)))
    del A, B, C1, C2, A1, B1
    torch.cuda.empty_cache()
    return {"raw_mismatch": raw_mismatch,
            "nz_mismatch": nz_mismatch,
            "ref_maxdiff_def": d1, "ref_maxdiff_best": d2}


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

GRID_M = (640, 768, 896, 1024, 2048)
results = {"seed": SEED, "baseline": [], "mixed": []}

# ---------- Phase 1: BASELINE (CRSM inactive) --------------------
say("")
say("=" * 68)
say("PHASE 1 -- BASELINE grid (CRSM inactive)")
say("=" * 68)
best_sols = {}
for m in GRID_M:
    sol, nsol = sweep_best(m, 4096, 4096)
    best_sols[m] = sol
for m in GRID_M:
    row = grid_row(m, best_sols[m])
    results["baseline"].append(row)
    say(f"M={m:>5}: default {row['def_tflops']:>6} TF | best "
        f"{row['best_tflops']:>6} TF (sol {row['best_sol']}) | "
        f"ratio {row['ratio']}x")
corr_base = correctness_1024(best_sols[1024])
results["correctness_baseline_1024"] = corr_base
say(f"correctness @1024 baseline: {json.dumps(corr_base)}")

# ---------- Phase 2: CRSM store resident, resolver alone ---------
say("")
say("=" * 68)
say("PHASE 2 -- CRSM hot tier resident; resolver alone")
say("=" * 68)
rng = np.random.default_rng(SEED)
store = build_store(200_000, rng, "cuda")
say(f"CRSM store: {store['n_concepts']} concepts, "
    f"{store['n_meanings']} meanings, {store['n_edges']} edges, "
    f"hot tier {store['hot_bytes']/1e6:.1f} MB")
results["crsm_store"] = {
    "concepts": store["n_concepts"],
    "meanings": store["n_meanings"],
    "edges": store["n_edges"],
    "hot_mb": round(store["hot_bytes"] / 1e6, 1)}

roots_g, ctx_g = make_queries(store, 300, rng)
bm, _bs = resolve(store, torch.from_numpy(roots_g).to("cuda"),
                  torch.from_numpy(ctx_g).to("cuda"))
rm, _rs = reference(store["np"], roots_g, ctx_g)
agree = int((bm.cpu().numpy() == rm).sum())
results["resolver_gate_300"] = agree
say(f"resolver correctness gate: {agree}/300 vs CPU reference")

# rotating query batches for bursts and throughput runs
QB = 8192
batches = []
for _ in range(16):
    r_q, c_q = make_queries(store, QB, rng)
    batches.append((torch.from_numpy(r_q).to("cuda"),
                    torch.from_numpy(c_q).to("cuda")))
bi = [0]


def burst(calls=2):
    for _ in range(calls):
        rt, ct = batches[bi[0] % len(batches)]
        bi[0] += 1
        resolve(store, rt, ct)


# resolver alone: sustained, batch 8192
for _ in range(5):
    burst(1)
torch.cuda.synchronize()
t0 = time.perf_counter()
n_calls = 0
while time.perf_counter() - t0 < 5.0:
    burst(1)
    n_calls += 1
torch.cuda.synchronize()
dt = time.perf_counter() - t0
alone_rate = n_calls * QB / dt
results["resolver_alone"] = {
    "batch": QB, "lookups_per_s": round(alone_rate),
    "ms_per_1k": round(1000.0 / alone_rate * 1000.0, 3)}
say(f"resolver alone (batch {QB}): {alone_rate:,.0f} lookups/s "
    f"({results['resolver_alone']['ms_per_1k']} ms per 1k)")

# resolver alone: prototype-style 200k batch (comparable to job-032)
r_big, c_big = make_queries(store, 200_000, rng)
rt_big = torch.from_numpy(r_big).to("cuda")
ct_big = torch.from_numpy(c_big).to("cuda")
ts_big = []
for _ in range(3):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    resolve(store, rt_big, ct_big)
    torch.cuda.synchronize()
    ts_big.append(time.perf_counter() - t0)
med_big = median(ts_big)
results["resolver_alone"]["ms_per_1k_batch200k"] = round(
    med_big / 200.0 * 1000.0, 3)
say(f"resolver alone (batch 200k): "
    f"{results['resolver_alone']['ms_per_1k_batch200k']} ms per 1k")
del rt_big, ct_big

# ---------- Phase 3: MIXED grid (interleaved, same stream) -------
say("")
say("=" * 68)
say("PHASE 3 -- MIXED grid: resolver bursts interleaved between")
say("every timed GEMM call (CRSM active, tier resident)")
say("=" * 68)
lookups_before = bi[0] * QB
for m in GRID_M:
    row = grid_row(m, best_sols[m], pre=lambda: burst(2))
    results["mixed"].append(row)
    say(f"M={m:>5}: default {row['def_tflops']:>6} TF | best "
        f"{row['best_tflops']:>6} TF (sol {row['best_sol']}) | "
        f"ratio {row['ratio']}x")
results["mixed_grid_lookups"] = (bi[0] * QB) - lookups_before
say(f"resolver lookups interleaved during mixed grid: "
    f"{results['mixed_grid_lookups']:,}")
corr_mix = correctness_1024(best_sols[1024],
                            pre=lambda: burst(2))
results["correctness_mixed_1024"] = corr_mix
say(f"correctness @1024 mixed: {json.dumps(corr_mix)}")

# ---------- Phase 4: CONCURRENT window (two streams) -------------
say("")
say("=" * 68)
say("PHASE 4 -- CONCURRENT: GEMM loop (main stream) + resolver")
say("loop (second stream), same wall window, M=1024")
say("=" * 68)


def gemm_only_window(m, algo, sol, seconds=5.0):
    n = k = 4096
    A = torch.randn(m * k, dtype=torch.float16, device="cuda")
    B = torch.randn(k * n, dtype=torch.float16, device="cuda")
    C = torch.zeros(m * n, dtype=torch.float16, device="cuda")
    for _ in range(10):
        gemm(A, B, C, m, n, k, algo, sol)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    calls = 0
    while time.perf_counter() - t0 < seconds:
        gemm(A, B, C, m, n, k, algo, sol)
        calls += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    del A, B, C
    torch.cuda.empty_cache()
    return 2.0 * m * n * k * calls / dt / 1e12


def concurrent_window(m, algo, sol, seconds=8.0):
    n = k = 4096
    A = torch.randn(m * k, dtype=torch.float16, device="cuda")
    B = torch.randn(k * n, dtype=torch.float16, device="cuda")
    C = torch.zeros(m * n, dtype=torch.float16, device="cuda")
    s2 = torch.cuda.Stream()
    for _ in range(10):
        gemm(A, B, C, m, n, k, algo, sol)
    with torch.cuda.stream(s2):
        burst(2)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    calls = 0
    lookups = 0
    j = 0
    while time.perf_counter() - t0 < seconds:
        gemm(A, B, C, m, n, k, algo, sol)
        calls += 1
        with torch.cuda.stream(s2):
            rt, ct = batches[j % len(batches)]
            resolve(store, rt, ct)
        lookups += QB
        j += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    del A, B, C
    torch.cuda.empty_cache()
    return {"gemm_tflops": round(
                2.0 * m * n * k * calls / dt / 1e12, 1),
            "resolver_per_s": round(lookups / dt),
            "gemm_calls": calls, "lookups": lookups,
            "seconds": round(dt, 2)}


conc = {}
for tag, algo, sol in (("default", ALGO_STD, 0),
                       ("best", ALGO_IDX, best_sols[1024])):
    alone_tf = gemm_only_window(1024, algo, sol)
    cw = concurrent_window(1024, algo, sol)
    conc[tag] = {"gemm_alone_tflops": round(alone_tf, 1), **cw}
    say(f"concurrent [{tag}]: GEMM alone {alone_tf:.1f} TF -> "
        f"{cw['gemm_tflops']} TF with resolver running; resolver "
        f"{cw['resolver_per_s']:,} lookups/s (alone: "
        f"{alone_rate:,.0f})")
results["concurrent_1024"] = conc

say("")
say("RESULTS JSON:")
say(json.dumps(results))
say("COMBINED CRSM DONE")
