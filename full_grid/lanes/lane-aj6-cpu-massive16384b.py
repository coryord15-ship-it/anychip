#!/usr/bin/env python3
"""Lane AJ6: CPU massive round 3 (long lane): fp32 NN/NT at 16384 + fp16 NN at 16384, 1 rep each. Full-grid run."""
import time, torch
cells=0
for dn, dt, mode in (("fp32",torch.float32,"NN"),("fp32",torch.float32,"NT"),("fp16",torch.float16,"NN")):
    try:
        n=16384; a=(torch.randn(n,n)*0.5).to(dt); b=(torch.randn(n,n)*0.5).to(dt)
        bb=b.t() if mode=="NT" else b
        t0=time.perf_counter(); c=a@bb; secs=time.perf_counter()-t0
        print(f"RUNS cpu massive {dn} {mode} {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s ({secs:.1f}s, 1 rep)", flush=True); cells+=1
        del a,b,bb,c
    except Exception as e:
        print(f"WONT cpu massive {dn} {mode} 16384: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
