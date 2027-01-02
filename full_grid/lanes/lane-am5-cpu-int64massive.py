#!/usr/bin/env python3
"""Lane AM5: CPU int64 massive 16384: int64 NN timed 16384, int32 NN timed 16384, int64 grade at 4096 (exactness). Full-grid run."""
import time, torch
cells=0
try:
    n=4096; a=torch.randint(-100,100,(n,n),dtype=torch.int64); b=torch.randint(-100,100,(n,n),dtype=torch.int64)
    c=a@b; ref=a.double()@b.double()
    exact=bool((c.double()==ref).all().item())
    print(f"RUNS cpu int64 grade {n}^3: exact={exact}", flush=True); cells+=1
    del a,b,c,ref
except Exception as e:
    print(f"WONT cpu int64 grade 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
for dt, nm in ((torch.int64,"int64"),(torch.int32,"int32")):
    try:
        n=16384; a=torch.randint(-10,10,(n,n),dtype=dt); b=torch.randint(-10,10,(n,n),dtype=dt)
        t0=time.perf_counter(); c=a@b; secs=time.perf_counter()-t0
        print(f"RUNS cpu {nm} NN {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s ({secs:.1f}s, 1 rep)", flush=True); cells+=1
        del a,b,c
    except Exception as e:
        print(f"WONT cpu {nm} NN 16384: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
