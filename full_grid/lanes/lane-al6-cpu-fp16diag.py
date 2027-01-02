#!/usr/bin/env python3
"""Lane AL6: CPU fp16 diagnostic rung (AJ6 long-pole probe): threads count, fp16 grade at 2048 vs fp64, fp16 NN timed at 8192 1 rep. Full-grid run."""
import time, torch
cells=0
print(f"INFO cpu threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)
try:
    n=2048; g=torch.Generator().manual_seed(163)
    a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
    ref=a.double()@b.double()
    c=a.half()@b.half()
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS cpu fp16 grade {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
    n=8192; a=(torch.randn(n,n)*0.5).half(); b=(torch.randn(n,n)*0.5).half()
    t0=time.perf_counter(); c=a@b; secs=time.perf_counter()-t0
    print(f"RUNS cpu fp16 NN {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s ({secs:.1f}s, 1 rep)", flush=True); cells+=1
    del a,b,c
except Exception as e:
    print(f"WONT cpu fp16 diag: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
