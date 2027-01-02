#!/usr/bin/env python3
"""Lane AS6: 9070 XT BF16 orientation ladder fill at healthy sizes: NT/TN/TT blocked 5 reps at 16384 and 20480, plus TT grade at 4096 vs fp64. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n in (16384,20480):
    for mode in ("NT","TN","TT"):
        try:
            a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
            aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
            _=aa@bb; torch.cuda.synchronize(); t0=time.perf_counter()
            for _ in range(5): c=aa@bb
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
            print(f"RUNS 9070xt bf16 {mode} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 5 reps)", flush=True); cells+=1
            del a,b,aa,bb,c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt bf16 {mode} {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
try:
    n=4096; a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
    ref=a.double().t()@b.double().t(); c=a.bfloat16().t()@b.bfloat16().t()
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS 9070xt bf16 TT grade {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 TT grade {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
