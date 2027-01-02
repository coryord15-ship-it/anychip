#!/usr/bin/env python3
"""Lane AP2: CPU BF16 (focus) 16384 orientations NT/TN/TT in 4 row-block chunks (S16), thread behavior recorded (S16.3); NT grade at 4096 vs fp64. Full-grid run."""
import time, torch
cells=0
print(f"INFO cpu torch_threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)
n=16384; chunk=4096
a=torch.randn(n,n,dtype=torch.bfloat16); b=torch.randn(n,n,dtype=torch.bfloat16)
for mode in ("NT","TN","TT"):
    try:
        aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
        tot=0.0
        for s in range(0,n,chunk):
            t0=time.perf_counter(); c=aa[s:s+chunk]@bb; secs=time.perf_counter()-t0; tot+=secs
            print(f"RUNS cpu bf16 {mode} chunk rows {s}-{s+chunk} of {n}^3: {secs:.2f}s", flush=True); del c
        print(f"RUNS cpu bf16 {mode} {n}^3 chunked-whole: {2.0*n**3/tot/1e12:.4f} TFLOP/s ({tot:.1f}s total, 4 chunks)", flush=True); cells+=1
        del aa,bb
    except Exception as e:
        print(f"WONT cpu bf16 {mode} chunked {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
del a,b
try:
    m=4096; x=torch.randn(m,m)*0.5; y=torch.randn(m,m)*0.5
    bb=y.t().contiguous().bfloat16(); xx=x.bfloat16()
    ref=x.double()@y.double().t(); c=xx@bb
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS cpu bf16 NT grade {m}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
except Exception as e:
    print(f"WONT cpu bf16 NT grade 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
