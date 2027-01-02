#!/usr/bin/env python3
"""Lane AI5: CPU fp64 massive orientations at 16384 NN/NT + fp32 TT 16384, 1 rep each (long lane). Full-grid run."""
import time, torch
cells=0
for dn, dt, modes in (("fp64",torch.float64,("NN","NT")),("fp32",torch.float32,("TT",))):
    for mode in modes:
        try:
            n=16384; a=(torch.randn(n,n)*0.5).to(dt); b=(torch.randn(n,n)*0.5).to(dt)
            aa=a.t() if mode in ("TN","TT") else a; bb=b.t() if mode in ("NT","TT") else b
            t0=time.perf_counter(); c=aa@bb; secs=time.perf_counter()-t0
            print(f"RUNS cpu massive {dn} {mode} {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s ({secs:.1f}s, 1 rep)", flush=True); cells+=1
            del a,b,aa,bb,c
        except Exception as e:
            print(f"WONT cpu massive {dn} {mode} 16384: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
