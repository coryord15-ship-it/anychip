#!/usr/bin/env python3
"""Lane AN3: CPU BF16 (focus format) orientations at 8192: NN/NT/TN/TT timed (1 rep), NN graded at 2048 vs fp64. Full-grid run."""
import time, torch
cells=0
try:
    n=2048; a=torch.randn(n,n)*0.5; b=torch.randn(n,n)*0.5
    ref=a.double()@b.double(); c=a.bfloat16()@b.bfloat16()
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS cpu bf16 NN grade {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"WONT cpu bf16 NN grade 2048: {type(e).__name__}: {str(e)[:200]}", flush=True)
for mode in ("NN","NT","TN","TT"):
    try:
        n=8192; a=torch.randn(n,n,dtype=torch.bfloat16); b=torch.randn(n,n,dtype=torch.bfloat16)
        aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
        t0=time.perf_counter(); c=aa@bb; secs=time.perf_counter()-t0
        print(f"RUNS cpu bf16 {mode} {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s ({secs:.1f}s, 1 rep)", flush=True); cells+=1
        del a,b,aa,bb,c
    except Exception as e:
        print(f"WONT cpu bf16 {mode} 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
