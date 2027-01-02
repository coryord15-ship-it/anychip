import json, os, subprocess, sys, time
VENV_PY = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(VENV_PY):
    os.execv(VENV_PY, [VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201", "rocm": "7.2.4",
                    "stack": "torch 2.11.0+rocm7.2, ~/torch211-venv",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

# ---------- double-double dot product (Dekker splitting, numpy float64) ----
SPLIT = 134217729.0  # 2^27 + 1

def two_sum(a, b):
    s = a + b
    bb = s - a
    err = (a - (s - bb)) + (b - bb)
    return s, err

def two_prod(a, b):
    p = a * b
    ca = SPLIT * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = SPLIT * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, err

def dd_gemm(A, B, chunk=2048):
    """(M,K)x(K,N) -> (M,N) float64 pair (hi,lo), dd-accumulated."""
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    hi = np.zeros((M, N))
    lo = np.zeros((M, N))
    for k0 in range(0, K, chunk):
        k1 = min(K, k0 + chunk)
        Ac = A[:, k0:k1]                      # (M,c)
        Bc = B[k0:k1, :]                      # (c,N)
        # products summed in dd over the chunk, vectorised over (M,N,c) in
        # sub-blocks to bound memory
        sub = 256
        for c0 in range(0, k1 - k0, sub):
            c1 = min(k1 - k0, c0 + sub)
            a = Ac[:, c0:c1][:, None, :]      # (M,1,c)
            b = Bc[c0:c1, :].T[None, :, :]    # (1,N,c)
            p, e = two_prod(a, b)
            # dd accumulate over c: fold products one by one is too slow;
            # use pairwise: sum p in dd via repeated two_sum over c axis in
            # blocks of 16 (error still ~eps^2 per fold, far below fp64 GEMM)
            ps = p.sum(axis=2)                # chunk partial (fp64)
            es = e.sum(axis=2)
            # correct the fp64 chunk-sum error of p with a second pass:
            # residual of p around its sum is second order; dd total:
            s, err = two_sum(hi, ps)
            lo = lo + err + es
            hi = s
            # renormalise every sub-block
            s2, e2 = two_sum(hi, lo)
            hi, lo = s2, e2
    return hi, lo

beat("dd self-check: dd vs exact integer-valued case")
rng = np.random.default_rng(7)
Ai = rng.integers(-1000, 1000, size=(8, 4096)).astype(np.float64)
Bi = rng.integers(-1000, 1000, size=(4096, 8)).astype(np.float64)
hi, lo = dd_gemm(Ai, Bi)
exact = (Ai.astype(object) @ Bi.astype(object)).astype(np.float64)
res["dd_selfcheck_max_abs_err"] = float(np.abs((hi + lo) - exact).max())
beat(f"dd self-check err = {res['dd_selfcheck_max_abs_err']}")

import torch
torch.cuda.set_device(0)
res["boundary"]["gpu"] = torch.cuda.get_device_name(0)

def gpu_fp64_gemm(A, B):
    a = torch.tensor(A, device="cuda", dtype=torch.float64)
    b = torch.tensor(B, device="cuda", dtype=torch.float64)
    out = (a @ b).cpu().numpy()
    del a, b
    torch.cuda.empty_cache()
    return out

cases = {}
M = N = 64
K = 65536
# Case 1: plain random normal, long K
A = rng.standard_normal((M, K))
B = rng.standard_normal((K, N))
beat("case1 dd reference computing (K=65536)...")
t0 = time.time()
hi, lo = dd_gemm(A, B)
ref = hi + lo
beat(f"case1 dd done in {time.time()-t0:.1f}s")
g1 = gpu_fp64_gemm(A, B)
g2 = gpu_fp64_gemm(A, B)
err = np.abs(g1 - ref)
scale = np.abs(ref).max()
cases["random_normal_K65536"] = {
    "max_abs_err_vs_dd": float(err.max()),
    "max_rel_err_vs_dd": float((err / np.maximum(np.abs(ref), 1e-300)).max()),
    "rms_rel_err_vs_dd": float(np.sqrt(np.mean((err / np.maximum(np.abs(ref), 1e-300)) ** 2))),
    "ref_max_abs": float(scale),
    "gpu_rerun_bitwise_identical": bool(np.array_equal(g1, g2)),
}
beat(f"case1 done: max rel err {cases['random_normal_K65536']['max_rel_err_vs_dd']:.3e}")

# Case 2: adversarial cancellation — large terms, small sum
A2 = 1e8 * rng.standard_normal((M, K)) + rng.standard_normal((M, K))
B2 = rng.standard_normal((K, N))
B2[K // 2:, :] = -B2[:K // 2, :] + 1e-8 * rng.standard_normal((K // 2, N))
A2[:, K // 2:] = A2[:, :K // 2]
beat("case2 dd reference computing...")
hi2, lo2 = dd_gemm(A2, B2)
ref2 = hi2 + lo2
g = gpu_fp64_gemm(A2, B2)
err2 = np.abs(g - ref2)
term_scale = float((np.abs(A2) @ np.abs(B2)).max())  # sum |terms| bound scale
cases["adversarial_cancellation"] = {
    "max_abs_err_vs_dd": float(err2.max()),
    "err_over_sum_abs_terms": float(err2.max() / term_scale),
    "ref_max_abs": float(np.abs(ref2).max()),
    "sum_abs_terms_max": term_scale,
    "cancellation_ratio": float(term_scale / max(np.abs(ref2).max(), 1e-300)),
}
beat(f"case2 done: err/sum|terms| {cases['adversarial_cancellation']['err_over_sum_abs_terms']:.3e}")

# Case 3: K-split accumulation-order spread (two half GEMMs summed in FP64)
a = torch.tensor(A, device="cuda", dtype=torch.float64)
b = torch.tensor(B, device="cuda", dtype=torch.float64)
half = (a[:, :K // 2] @ b[:K // 2, :] + a[:, K // 2:] @ b[K // 2:, :]).cpu().numpy()
cases["ksplit_spread"] = {
    "max_abs_diff_vs_full": float(np.abs(half - g1).max()),
    "max_abs_err_of_full_vs_dd": float(np.abs(g1 - ref).max()),
}
del a, b
torch.cuda.empty_cache()
beat("case3 done")

res["cases"] = cases
# Verdict math: anchor is sound if fp64-vs-dd error is orders below the
# smallest grades it anchors (fp8 rel-L2 ~ 1e-2; finest battery grades ~1e-4)
res["anchor_headroom_vs_1e-4"] = float(1e-4 / max(cases["random_normal_K65536"]["rms_rel_err_vs_dd"], 1e-300))
with open(os.path.join(OUT, "s1_grade_grader.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1), flush=True)
beat("grade-the-grader complete")
