#!/usr/bin/env python3
"""Lane AF6: CPU long-float anchors DEPTH: numpy float128 (x86 float80)
GEMM timed at 1024/2048 and graded against itself at higher precision via
float64 split reference at 512; extends lane AA6 (3 cells) to depth sizes.
Layer-0 anchor family. Full-grid run."""
import time, numpy as np
cells = 0
for n in (1024, 2048):
    try:
        rng = np.random.default_rng(43)
        a = (rng.standard_normal((n, n)) * 0.5).astype(np.longdouble)
        b = (rng.standard_normal((n, n)) * 0.5).astype(np.longdouble)
        t0 = time.perf_counter(); c = a @ b; secs = time.perf_counter() - t0
        print(f"RUNS cpu float128(np.longdouble) {n}^3: {2.0*n**3/secs/1e12:.5f} TFLOP/s ({secs:.1f}s, 1 rep)", flush=True)
        cells += 1
        del a, b, c
    except Exception as e:
        print(f"WONT cpu float128 {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n = 512
    rng = np.random.default_rng(47)
    a = (rng.standard_normal((n, n)) * 0.5).astype(np.longdouble)
    b = (rng.standard_normal((n, n)) * 0.5).astype(np.longdouble)
    c = a @ b
    ref = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.longdouble)
    err = float(np.mean(np.abs(c - ref) / np.maximum(np.abs(ref), 1e-6)))
    print(f"RUNS cpu float128 grade {n}^3 vs float64-split ref: mean-rel-diff={err:.6f}", flush=True)
    cells += 1
except Exception as e:
    print(f"WONT cpu float128 grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
