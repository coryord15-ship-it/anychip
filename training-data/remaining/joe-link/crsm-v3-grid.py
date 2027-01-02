# crsm-v3-grid.py -- CRSM v3, part 2: the interleaved mixed
# grid on the NEW (BFS cache-shaped) layout, plus a CPU-only
# look at a barycenter-refined ordering's scatter metrics.
#
# Rebuilds the job-032 store and the Phase-2 BFS permutation
# deterministically (identical rng streams to crsm-v3-layout
# .py), re-verifies the hard gate (300/300 on the new store +
# 8192/8192 inverse-mapped agreement, scores bit-identical),
# then runs the v2 harness's mixed condition with resolver
# bursts served from the REORDERED store: GEMM default vs
# best pick, M in {640,768,896,1024,2048}, N=K=4096, Nigel's
# signed inputs, resolver bursts (2 x 8192) interleaved before
# every timed GEMM call. Baseline grid (CRSM inactive) is run
# in the same session for the side-by-side.
#
# Also: barycenter refinement of the BFS order (CPU only) --
# 8 passes of "move each concept toward the mean position of
# its graph neighbors", the standard linear-arrangement
# heuristic the plain BFS lacks. Its scatter metrics are
# reported next to the BFS layout's; its physical line count
# is the number that decides whether any further A/B on it
# could possibly say anything new.
import ctypes
import glob
import hashlib
import json
import os
import site
import sys
import time
from collections import deque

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

say("CRSM v3 GRID: mixed grid on the BFS-reordered layout")
say(f"seed: {SEED}")
say(f"torch: {torch.__version__}  hip: {torch.version.hip}")
say(f"device: {torch.cuda.get_device_name(0)}  "
    f"arch: {torch.cuda.get_device_properties(0).gcnArchName}")
dll_path = os.path.join(ROCBLAS_DIR, "rocblas.dll")
h = hashlib.sha256()
with open(dll_path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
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


def paired_timing(A1, B1, C1, C2, m, n, k, best_sol, pre=None):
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


# ---------- CRSM store (job-032 construction, verbatim) ----------
EDGES_PER_MEANING = 8
CTX = 4
MAX_MEANINGS = 4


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
    store["counts_c"] = store["m_off"][1:] - store["m_off"][:-1]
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


# ---------- v2 resolver: sync-free, fixed-shape, preallocated ----
_ws_cache = {}


def get_ws(store, q):
    if q in _ws_cache:
        return _ws_cache[q]
    dev = store["m_off"].device
    e = q * MAX_MEANINGS * EDGES_PER_MEANING
    ws = {
        "starts": torch.empty(q, device=dev, dtype=torch.int64),
        "cnt": torch.empty(q, device=dev, dtype=torch.int64),
        "m_pos": torch.empty(q, MAX_MEANINGS, device=dev,
                             dtype=torch.int64),
        "valid": torch.empty(q, MAX_MEANINGS, device=dev,
                             dtype=torch.bool),
        "nvalid": torch.empty(q, MAX_MEANINGS, device=dev,
                              dtype=torch.bool),
        "gath": torch.empty(e, device=dev, dtype=torch.int64),
        "e_pos": torch.empty(e, device=dev, dtype=torch.int64),
        "slot_of_e": torch.arange(e, device=dev, dtype=torch.int64)
                     // EDGES_PER_MEANING,
        "within_e": torch.arange(e, device=dev, dtype=torch.int64)
                    % EDGES_PER_MEANING,
        "t": torch.empty(e, device=dev, dtype=torch.int32),
        "ctx_e": torch.empty(e, CTX, device=dev,
                             dtype=torch.int32),
        "eqb": torch.empty(e, CTX, device=dev, dtype=torch.bool),
        "matchb": torch.empty(e, device=dev, dtype=torch.bool),
        "matchf": torch.empty(e, device=dev, dtype=torch.float32),
        "w": torch.empty(e, device=dev, dtype=torch.float32),
        "m_sc": torch.empty(q, MAX_MEANINGS, device=dev,
                            dtype=torch.float32),
        "best_score": torch.empty(q, device=dev,
                                  dtype=torch.float32),
        "isbest": torch.empty(q, MAX_MEANINGS, device=dev,
                              dtype=torch.bool),
        "cand": torch.empty(q, MAX_MEANINGS, device=dev,
                            dtype=torch.int64),
        "best_m": torch.empty(q, device=dev, dtype=torch.int64),
        "arange4": torch.arange(MAX_MEANINGS, device=dev,
                                dtype=torch.int64),
        "arange8": torch.arange(EDGES_PER_MEANING, device=dev,
                                dtype=torch.int64),
        "q_idx": torch.arange(q, device=dev, dtype=torch.int64)
                 .repeat_interleave(MAX_MEANINGS
                                    * EDGES_PER_MEANING),
        "nm_buf": torch.full((q, MAX_MEANINGS),
                             store["n_meanings"], device=dev,
                             dtype=torch.int64),
        "neg": torch.tensor(-1e30, device=dev,
                            dtype=torch.float32),
    }
    ws["mpos_flat"] = ws["m_pos"].view(-1)
    ws["w3"] = ws["w"].view(q, MAX_MEANINGS, EDGES_PER_MEANING)
    _ws_cache[q] = ws
    return ws


def resolve2(store, roots_t, ctx_t):
    q = roots_t.shape[0]
    ws = get_ws(store, q)
    torch.index_select(store["m_off"], 0, roots_t,
                       out=ws["starts"])
    torch.index_select(store["counts_c"], 0, roots_t,
                       out=ws["cnt"])
    torch.add(ws["starts"].unsqueeze(1), ws["arange4"],
              out=ws["m_pos"])
    torch.lt(ws["arange4"].unsqueeze(0), ws["cnt"].unsqueeze(1),
             out=ws["valid"])
    torch.logical_not(ws["valid"], out=ws["nvalid"])
    ws["m_pos"].masked_fill_(ws["nvalid"], 0)
    torch.index_select(ws["mpos_flat"], 0, ws["slot_of_e"],
                       out=ws["gath"])
    torch.mul(ws["gath"], EDGES_PER_MEANING, out=ws["gath"])
    torch.add(ws["gath"], ws["within_e"], out=ws["e_pos"])
    torch.index_select(store["target"], 0, ws["e_pos"],
                       out=ws["t"])
    torch.index_select(ctx_t, 0, ws["q_idx"], out=ws["ctx_e"])
    torch.eq(ws["t"].unsqueeze(1), ws["ctx_e"], out=ws["eqb"])
    torch.any(ws["eqb"], 1, out=ws["matchb"])
    ws["matchf"].copy_(ws["matchb"])
    torch.index_select(store["weight"], 0, ws["e_pos"],
                       out=ws["w"])
    torch.mul(ws["w"], ws["matchf"], out=ws["w"])
    torch.sum(ws["w3"], 2, out=ws["m_sc"])
    torch.where(ws["valid"], ws["m_sc"], ws["neg"],
                out=ws["m_sc"])
    torch.amax(ws["m_sc"], 1, out=ws["best_score"])
    torch.eq(ws["m_sc"], ws["best_score"].unsqueeze(1),
             out=ws["isbest"])
    torch.logical_and(ws["isbest"], ws["valid"],
                      out=ws["isbest"])
    torch.where(ws["isbest"], ws["m_pos"], ws["nm_buf"],
                out=ws["cand"])
    torch.amin(ws["cand"], 1, out=ws["best_m"])
    return ws["best_m"], ws["best_score"]


# ---------- permutation + metrics (same code as job 1) -------------
def build_permutation(npd, sample_roots):
    m_off, target = npd["m_off"], npd["target"]
    C = len(m_off) - 1
    counts_c = m_off[1:] - m_off[:-1]
    concept_of_meaning = np.repeat(np.arange(C), counts_c)
    edge_src = np.repeat(concept_of_meaning, EDGES_PER_MEANING)
    in_deg = np.bincount(target.astype(np.int64), minlength=C)
    root_freq = np.bincount(sample_roots, minlength=C)
    ref = in_deg + root_freq
    order = np.lexsort((target, -ref[target.astype(np.int64)],
                        edge_src))
    src_s = edge_src[order]
    tgt_s = target[order].astype(np.int64)
    keep = np.ones(len(order), dtype=bool)
    keep[1:] = ((src_s[1:] != src_s[:-1])
                | (tgt_s[1:] != tgt_s[:-1]))
    src_u = src_s[keep]
    tgt_u = tgt_s[keep]
    adj_off = np.zeros(C + 1, dtype=np.int64)
    np.cumsum(np.bincount(src_u, minlength=C), out=adj_off[1:])
    tgt_list = tgt_u.tolist()
    adj = adj_off.tolist()
    seeds = np.argsort(-ref, kind="stable").tolist()
    new_id = np.empty(C, dtype=np.int64)
    old_at_new = np.empty(C, dtype=np.int64)
    visited = bytearray(C)
    pos = 0
    for s in seeds:
        if visited[s]:
            continue
        visited[s] = 1
        dq = deque([s])
        while dq:
            c = dq.popleft()
            new_id[c] = pos
            old_at_new[pos] = c
            pos += 1
            for nb in tgt_list[adj[c]:adj[c + 1]]:
                if not visited[nb]:
                    visited[nb] = 1
                    dq.append(nb)
    assert pos == C, f"BFS visited {pos} of {C}"
    return new_id, old_at_new


def permute_store(store, new_id, old_at_new):
    npd = store["np"]
    m_off, e_off, target, weight = (npd["m_off"], npd["e_off"],
                                    npd["target"], npd["weight"])
    C = store["n_concepts"]
    M = store["n_meanings"]
    E = store["n_edges"]
    counts_c = m_off[1:] - m_off[:-1]
    counts_new = counts_c[old_at_new]
    m_off_new = np.zeros(C + 1, dtype=np.int64)
    np.cumsum(counts_new, out=m_off_new[1:])
    assert int(m_off_new[-1]) == M
    concept_of_meaning = np.repeat(np.arange(C), counts_c)
    within = np.arange(M) - m_off[concept_of_meaning]
    new_m = (m_off_new[new_id[concept_of_meaning]] + within)
    inv_m = np.empty(M, dtype=np.int64)
    inv_m[new_m] = np.arange(M)
    old_e = np.arange(E)
    new_e = new_m[old_e // EDGES_PER_MEANING] * EDGES_PER_MEANING \
        + (old_e % EDGES_PER_MEANING)
    target_new = np.empty(E, dtype=np.int32)
    weight_new = np.empty(E, dtype=np.float32)
    target_new[new_e] = new_id[target.astype(np.int64)]
    weight_new[new_e] = weight
    e_off_new = np.arange(0, (M + 1) * EDGES_PER_MEANING,
                          EDGES_PER_MEANING, dtype=np.int64)
    assert np.array_equal(np.sort(weight_new), np.sort(weight))
    assert np.array_equal(
        np.sort(target_new.astype(np.int64)),
        np.sort(new_id[target.astype(np.int64)]))
    np_new = {"m_off": m_off_new, "e_off": e_off_new,
              "target": target_new, "weight": weight_new}
    out = {
        "m_off": torch.from_numpy(m_off_new).to("cuda"),
        "e_off": torch.from_numpy(e_off_new).to("cuda"),
        "target": torch.from_numpy(target_new).to("cuda"),
        "weight": torch.from_numpy(weight_new).to("cuda"),
        "n_concepts": C, "n_meanings": M, "n_edges": E,
        "np": np_new,
    }
    out["counts_c"] = out["m_off"][1:] - out["m_off"][:-1]
    out["hot_bytes"] = int(sum(out[k].nbytes
                               for k in ("m_off", "e_off", "target",
                                         "weight")))
    assert out["hot_bytes"] == store["hot_bytes"]
    return out, inv_m


def walk_pairs(npd, roots):
    m_off, target = npd["m_off"], npd["target"]
    counts = m_off[roots + 1] - m_off[roots]
    total_m = int(counts.sum())
    offs = np.zeros(len(roots) + 1, dtype=np.int64)
    np.cumsum(counts, out=offs[1:])
    base = np.repeat(m_off[roots] - offs[:-1], counts)
    m_ids = base + np.arange(total_m, dtype=np.int64)
    e_ids = (m_ids[:, None] * EDGES_PER_MEANING
             + np.arange(EDGES_PER_MEANING)).ravel()
    q_of = np.repeat(np.arange(len(roots)), counts
                     * EDGES_PER_MEANING)
    return (np.repeat(roots, counts * EDGES_PER_MEANING),
            target[e_ids], q_of, e_ids)


def scatter_metrics(npd, sample_roots, batch_roots_list, label):
    m_off, e_off, target = (npd["m_off"], npd["e_off"],
                            npd["target"])
    C = len(m_off) - 1
    out = {"layout": label}
    counts_c = m_off[1:] - m_off[:-1]
    concept_of_meaning = np.repeat(np.arange(C), counts_c)
    src_all = np.repeat(concept_of_meaning, EDGES_PER_MEANING)
    d_all = np.abs(src_all - target.astype(np.int64))
    out["m1_mean_abs_id_dist_all_edges"] = round(
        float(d_all.mean()), 1)
    r_of, t_of, q_of, _e = walk_pairs(npd, sample_roots)
    d_walk = np.abs(r_of - t_of)
    out["m1_mean_abs_id_dist_walk"] = round(
        float(d_walk.mean()), 1)
    out["m1_median_abs_id_dist_walk"] = round(
        float(np.median(d_walk)), 1)
    hi = sample_roots.astype(np.int64).copy()
    lo = sample_roots.astype(np.int64).copy()
    np.maximum.at(hi, q_of, t_of)
    np.minimum.at(lo, q_of, t_of)
    span = hi - lo
    out["m2_mean_neighborhood_span"] = round(float(span.mean()), 1)
    out["m2_median_neighborhood_span"] = round(
        float(np.median(span)), 1)
    out["m4b_frac_walk_refs_within_4096"] = round(
        float((d_walk <= 4096).mean()), 4)
    in_deg = np.bincount(target.astype(np.int64), minlength=C)
    root_freq = np.bincount(sample_roots, minlength=C)
    ref = in_deg + root_freq
    top = np.argsort(-ref, kind="stable")[:4096]
    out["m4a_top4096_referenced_id_span"] = int(
        top.max() - top.min() + 1)
    tier_lines = int(sum(npd[k].nbytes for k in
                         ("m_off", "e_off", "target", "weight"))
                     // 128)
    out["tier_lines_128b"] = tier_lines
    for tag, broots in batch_roots_list:
        counts = m_off[broots + 1] - m_off[broots]
        total_m = int(counts.sum())
        offs = np.zeros(len(broots) + 1, dtype=np.int64)
        np.cumsum(counts, out=offs[1:])
        base = np.repeat(m_off[broots] - offs[:-1], counts)
        m_ids = base + np.arange(total_m, dtype=np.int64)
        e_ids = (m_ids[:, None] * EDGES_PER_MEANING
                 + np.arange(EDGES_PER_MEANING)).ravel()
        lines = (len(np.unique(np.concatenate(
                    (broots // 16, (broots + 1) // 16))))
                 + len(np.unique(np.concatenate(
                    (m_ids // 16, (m_ids + 1) // 16))))
                 + 2 * len(np.unique(e_ids // 32)))
        out[f"m3_lines_batch_{tag}"] = int(lines)
        out[f"m3_footprint_mb_batch_{tag}"] = round(
            lines * 128 / 1e6, 2)
        out[f"m3_pct_of_tier_batch_{tag}"] = round(
            100.0 * lines / tier_lines, 1)
    return out


def refine_barycenter(npd, new_id, passes=8):
    """Barycenter refinement of an ordering: repeatedly move
    each concept toward the mean position of its graph
    neighbors (out + in), re-rank. Deterministic."""
    m_off, target = npd["m_off"], npd["target"]
    C = len(m_off) - 1
    counts_c = m_off[1:] - m_off[:-1]
    concept_of_meaning = np.repeat(np.arange(C), counts_c)
    edge_src = np.repeat(concept_of_meaning, EDGES_PER_MEANING)
    order = np.lexsort((target, edge_src))
    src_s = edge_src[order]
    tgt_s = target[order].astype(np.int64)
    keep = np.ones(len(order), dtype=bool)
    keep[1:] = ((src_s[1:] != src_s[:-1])
                | (tgt_s[1:] != tgt_s[:-1]))
    src_u, tgt_u = src_s[keep], tgt_s[keep]
    pos = new_id.astype(np.float64)
    for _ in range(passes):
        s_out = np.bincount(src_u, weights=pos[tgt_u],
                            minlength=C)
        c_out = np.bincount(src_u, minlength=C)
        s_in = np.bincount(tgt_u, weights=pos[src_u],
                           minlength=C)
        c_in = np.bincount(tgt_u, minlength=C)
        bary = (s_out + s_in + pos) / (c_out + c_in + 1)
        rank = np.lexsort((pos, bary))
        newpos = np.empty(C, dtype=np.float64)
        newpos[rank] = np.arange(C)
        if np.array_equal(newpos, pos):
            break
        pos = newpos
    rid = pos.astype(np.int64)
    rold = np.empty(C, dtype=np.int64)
    rold[rid] = np.arange(C)
    return rid, rold


# ---------- main -----------------------------------------------------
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
results = {"seed": SEED, "job": "crsm-v3-grid"}

rng_main = np.random.default_rng(SEED)
store_old = build_store(200_000, rng_main, "cuda")
say(f"store: {store_old['n_concepts']} concepts, "
    f"{store_old['n_meanings']} meanings, "
    f"{store_old['n_edges']} edges, hot tier "
    f"{store_old['hot_bytes']/1e6:.1f} MB")
rng_sample = np.random.default_rng(SEED + 777)
sample_roots, sample_ctx = make_queries(store_old, 200_000,
                                        rng_sample)
rng_batch = np.random.default_rng(SEED + 333)
batches_np = [make_queries(store_old, 8192, rng_batch)
              for _ in range(16)]
big_np = make_queries(store_old, 200_000, rng_batch)
say("query streams built (identical to crsm-v3-layout)")

new_id, old_at_new = build_permutation(store_old["np"],
                                       sample_roots)
store_new, inv_m = permute_store(store_old, new_id, old_at_new)
say("BFS permutation rebuilt; new store ready")

# ---- hard gate re-check (identical streams to job 1) ----
gate = {}
rng_gate2 = np.random.default_rng(SEED + 556)
g2_roots, g2_ctx = make_queries(store_new, 300, rng_gate2)
rm1, _ = reference(store_new["np"], g2_roots, g2_ctx)
bm1, _ = resolve2(store_new,
                  torch.from_numpy(g2_roots).to("cuda"),
                  torch.from_numpy(g2_ctx).to("cuda"))
gate["new_vs_cpu_ref_300"] = int(
    (bm1.cpu().numpy().copy() == rm1).sum())
rng_fresh = np.random.default_rng(SEED + 999)
fresh_roots, fresh_ctx = make_queries(store_old, 8192, rng_fresh)
bm_old, bs_old = resolve2(
    store_old, torch.from_numpy(fresh_roots).to("cuda"),
    torch.from_numpy(fresh_ctx).to("cuda"))
bm_old_np = bm_old.cpu().numpy().copy()
bs_old_np = bs_old.cpu().numpy().copy()
fr_new = new_id[fresh_roots]
fc_new = new_id[fresh_ctx.astype(np.int64)].astype(np.int32)
bm_new, bs_new = resolve2(
    store_new, torch.from_numpy(fr_new).to("cuda"),
    torch.from_numpy(fc_new).to("cuda"))
bm_back = inv_m[bm_new.cpu().numpy().copy()]
bs_new_np = bs_new.cpu().numpy().copy()
gate["agree_8192_best_m"] = int((bm_back == bm_old_np).sum())
gate["score_max_abs_diff"] = float(
    np.abs(bs_new_np - bs_old_np).max())
say(f"gate re-check: new-vs-ref "
    f"{gate['new_vs_cpu_ref_300']}/300; agreement "
    f"{gate['agree_8192_best_m']}/8192; score diff "
    f"{gate['score_max_abs_diff']}")
results["gate"] = gate
if not (gate["new_vs_cpu_ref_300"] == 300
        and gate["agree_8192_best_m"] == 8192
        and gate["score_max_abs_diff"] == 0.0):
    say("!! GATE FAILED -- grid skipped.")
    say("RESULTS JSON:")
    say(json.dumps(results))
    say("CRSM V3 GRID DONE (GATE FAILED)")
    sys.exit(0)
say("GATE PASSED (bit-exact)")

# ---- barycenter-refined ordering: scatter metrics only ----
say("")
say("=" * 68)
say("REFINED ORDER (barycenter, CPU): scatter metrics")
say("=" * 68)
rid, rold = refine_barycenter(store_old["np"], new_id)
store_ref, _inv_r = permute_store(store_old, rid, rold)
met_ref = scatter_metrics(
    store_ref["np"], rid[sample_roots],
    [("8192", rid[batches_np[0][0]]), ("200000", rid[big_np[0]])],
    "barycenter-refined")
results["metrics_refined"] = met_ref
say(json.dumps(met_ref, indent=1))
del store_ref
torch.cuda.empty_cache()

# ---- baseline grid (CRSM inactive) ----
say("")
say("=" * 68)
say("BASELINE grid (CRSM inactive)")
say("=" * 68)
best_sols = {}
for m in GRID_M:
    sol, nsol = sweep_best(m, 4096, 4096)
    best_sols[m] = sol
    say(f"  sweep M={m}: best sol {sol} of {nsol}")
results["baseline"] = []
for m in GRID_M:
    row = grid_row(m, best_sols[m])
    results["baseline"].append(row)
    say(f"M={m:>5}: default {row['def_tflops']:>6} TF | best "
        f"{row['best_tflops']:>6} TF (sol {row['best_sol']}) | "
        f"ratio {row['ratio']}x")
corr_base = correctness_1024(best_sols[1024])
results["correctness_baseline_1024"] = corr_base
say(f"correctness @1024 baseline: {json.dumps(corr_base)}")

# ---- mixed grid: bursts from the REORDERED store ----
say("")
say("=" * 68)
say("MIXED grid: v2 resolver bursts (REORDERED store)")
say("interleaved between every timed GEMM call")
say("=" * 68)
batches_new_t = [
    (torch.from_numpy(new_id[r]).to("cuda"),
     torch.from_numpy(
         new_id[c.astype(np.int64)].astype(np.int32)).to("cuda"))
    for r, c in batches_np]
bi = [0]
QB = 8192


def burst_new(calls=2):
    for _ in range(calls):
        rt, ct = batches_new_t[bi[0] % len(batches_new_t)]
        bi[0] += 1
        resolve2(store_new, rt, ct)


results["mixed"] = []
lookups_before = bi[0] * QB
for m in GRID_M:
    row = grid_row(m, best_sols[m], pre=lambda: burst_new(2))
    results["mixed"].append(row)
    say(f"M={m:>5}: default {row['def_tflops']:>6} TF | best "
        f"{row['best_tflops']:>6} TF (sol {row['best_sol']}) | "
        f"ratio {row['ratio']}x")
results["mixed_grid_lookups"] = (bi[0] * QB) - lookups_before
say(f"resolver lookups (reordered store) interleaved during "
    f"mixed grid: {results['mixed_grid_lookups']:,}")
corr_mix = correctness_1024(best_sols[1024],
                            pre=lambda: burst_new(2))
results["correctness_mixed_1024"] = corr_mix
say(f"correctness @1024 mixed: {json.dumps(corr_mix)}")

say("")
say("RESULTS JSON:")
say(json.dumps(results))
say("CRSM V3 GRID DONE")
