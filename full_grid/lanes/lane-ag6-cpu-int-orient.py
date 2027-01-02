#!/usr/bin/env python3
"""Lane AG6: CPU integer orientations DEPTH: int32/int64 GEMM in NT/TN/TT
at 4096 with exactness grade vs int64 reference (NN is on record in AE4).
Integer exactness across orientations is the grade. Full-grid run."""
import time, torch
cells = 0
for dn, dt in (("int32", torch.int32), ("int64", torch.int64)):
    for mode in ("NT", "TN", "TT"):
        try:
            n = 4096; g = torch.Generator().manual_seed(71)
            a = torch.randint(-8, 8, (n, n), generator=g).to(dt)
            b = torch.randint(-8, 8, (n, n), generator=g).to(dt)
            aa = a.t() if mode in ("TN", "TT") else a
            bb = b.t() if mode in ("NT", "TT") else b
            t0 = time.perf_counter(); c = aa @ bb; secs = time.perf_counter() - t0
            ref = (a.long().t() if mode in ("TN", "TT") else a.long()) @ (b.long().t() if mode in ("NT", "TT") else b.long())
            exact = bool((c.long() == ref).all())
            print(f"RUNS cpu int {dn} {mode} {n}^3: exact={exact} time={secs:.1f}s eff={2.0*n**3/secs/1e12:.4f} TFLOP/s", flush=True); cells += 1
            del a, b, aa, bb, c, ref
        except Exception as e:
            print(f"WONT cpu int {dn} {mode} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
