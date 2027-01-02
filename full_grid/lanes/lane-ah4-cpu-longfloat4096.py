#!/usr/bin/env python3
"""Lane AH4: CPU long-float top rung: float128 GEMM timed at 4096 + grade at 1024. Full-grid run."""
import time, numpy as np
cells = 0
try:
    n = 4096; rng = np.random.default_rng(79)
    a = (rng.standard_normal((n, n)) * 0.5).astype(np.longdouble)
    b = (rng.standard_normal((n, n)) * 0.5).astype(np.longdouble)
    t0 = time.perf_counter(); c = a @ b; secs = time.perf_counter() - t0
    print(f"RUNS cpu float128 top {n}^3: {2.0*n**3/secs/1e12:.5f} TFLOP/s ({secs:.1f}s, 1 rep)", flush=True); cells += 1
    del a, b, c
except Exception as e:
    print(f"WONT cpu float128 top 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n = 1024; rng = np.random.default_rng(83)
    a = (rng.standard_normal((n, n)) * 0.5).astype(np.longdouble)
    b = (rng.standard_normal((n, n)) * 0.5).astype(np.longdouble)
    c = a @ b
    ref = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.longdouble)
    err = float(np.mean(np.abs(c - ref) / np.maximum(np.abs(ref), 1e-6)))
    print(f"RUNS cpu float128 grade {n}^3 vs float64-split ref: mean-rel-diff={err:.6f}", flush=True); cells += 1
except Exception as e:
    print(f"WONT cpu float128 grade 1024: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
