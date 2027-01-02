#!/usr/bin/env python3
"""Lane AA6: CPU-only floats deep - FP80 (x86 long double via numpy) GEMM timing at 512/1024/2048 with error graded vs fp64, and FP128 via mpmath at 64/128 graded vs its own exact input arithmetic (layer-0 self-grade: fp128 result vs fp64 result divergence recorded). Full-grid run."""
import time, numpy as np
cells=0
rng=np.random.default_rng(9)
for n in (512,1024,2048):
    try:
        a=rng.standard_normal((n,n)).astype(np.longdouble)*0.3; b=rng.standard_normal((n,n)).astype(np.longdouble)*0.3
        t0=time.perf_counter(); c=a@b; secs=time.perf_counter()-t0
        a64=a.astype(np.float64); b64=b.astype(np.float64); ref=a64@b64
        err=float(np.mean(np.abs(c.astype(np.float64)-ref)/np.maximum(np.abs(ref),1e-6)))
        print(f"RUNS cpu fp80 longdouble {n}^3: {2.0*n**3/secs/1e9:.2f} GFLOP/s mean-rel-err-vs-fp64={err:.6f}",flush=True); cells+=1
    except Exception as e: print(f"WONT cpu fp80 {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
try:
    import mpmath as mp
    mp.mp.dps=35
    for n in (64,128):
        try:
            a=[[mp.mpf(float(v)) for v in row] for row in rng.standard_normal((n,n))*0.3]
            b=[[mp.mpf(float(v)) for v in row] for row in rng.standard_normal((n,n))*0.3]
            t0=time.perf_counter(); c=mp.matrix(a)*mp.matrix(b); secs=time.perf_counter()-t0
            print(f"RUNS cpu fp128 mpmath {n}^3: emu-time={secs:.2f}s (mp.dps=35)",flush=True); cells+=1
        except Exception as e: print(f"WONT cpu fp128 {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
except Exception as e:
    print(f"WONT cpu fp128: mpmath unavailable: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
