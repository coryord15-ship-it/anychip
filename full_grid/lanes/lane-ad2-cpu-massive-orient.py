#!/usr/bin/env python3
"""Lane AD2: CPU massive orientations - fp32/fp64 at 8192 and 16384 in NT/TN/TT (NN already graded in lanes S/U/Z2), 1 rep timed, plus fp32 16384 NN reps for a stable top-rung rate. Full-grid run."""
import time, torch
cells=0
def orient(a,b,mode):
    if mode=="NN": return a,b
    if mode=="NT": return a,b.t()
    if mode=="TN": return a.t(),b
    return a.t(),b.t()
for dn,dt in (("fp32",torch.float32),("fp64",torch.float64)):
    for n in (8192,16384):
        for mode in ("NT","TN","TT"):
            try:
                a0=torch.randn(n,n,dtype=dt)*0.5; b0=torch.randn(n,n,dtype=dt)*0.5
                a,b=orient(a0,b0,mode)
                t0=time.perf_counter(); c=a@b; secs=time.perf_counter()-t0
                print(f"RUNS cpu massive {dn} {mode} {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s (1 rep)",flush=True); cells+=1
                del a0,b0,a,b,c
            except Exception as e: print(f"WONT cpu massive {dn} {mode} {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
try:
    n=16384; a=torch.randn(n,n)*0.5; b=torch.randn(n,n)*0.5
    c=a@b; t0=time.perf_counter()
    for _ in range(3): c=a@b
    secs=(time.perf_counter()-t0)/3
    print(f"RUNS cpu massive fp32 NN {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s (3 reps)",flush=True); cells+=1
except Exception as e: print(f"WONT cpu massive fp32 NN 16384^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
