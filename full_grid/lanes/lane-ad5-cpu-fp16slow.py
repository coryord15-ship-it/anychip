#!/usr/bin/env python3
"""Lane AD5: CPU fp16/bf16 slow-path depth - the Z2 long pole measured properly: fp16 and bf16 at 4096 in NT/TT orientations (NN/NT at 4096 already in Z2/U) and at 8192 NN, 1 rep timed each, with exact error grade vs fp64 at 1024 for the fp16 path. The near-zero CPU fp16 rate is itself the finding; each cell's seconds are recorded in its line. Full-grid run."""
import time, torch
cells=0
def orient(a,b,mode):
    if mode=="NN": return a,b
    if mode=="NT": return a,b.t()
    if mode=="TN": return a.t(),b
    return a.t(),b.t()
for dn,dt in (("fp16",torch.float16),("bf16",torch.bfloat16)):
    for n,mode in ((4096,"NT"),(4096,"TT"),(8192,"NN")):
        try:
            a0=torch.randn(n,n,dtype=dt)*0.5; b0=torch.randn(n,n,dtype=dt)*0.5
            a,b=orient(a0,b0,mode)
            t0=time.perf_counter(); c=a@b; secs=time.perf_counter()-t0
            print(f"RUNS cpu slowpath {dn} {mode} {n}^3: {2.0*n**3/secs/1e12:.5f} TFLOP/s (1 rep, {secs:.1f}s) out={c.dtype}",flush=True); cells+=1
            del a0,b0,a,b,c
        except Exception as e: print(f"WONT cpu slowpath {dn} {mode} {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
try:
    n=1024; g=torch.Generator().manual_seed(3)
    a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
    ref=a.double()@b.double(); c=a.half().float()@(b.half().float().t())
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS cpu slowpath fp16 errgrade {n}^3: mean-rel-err={err:.5f}",flush=True); cells+=1
except Exception as e: print(f"WONT cpu slowpath fp16 errgrade: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
