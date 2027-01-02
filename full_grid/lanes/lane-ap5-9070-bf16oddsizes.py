#!/usr/bin/env python3
"""Lane AP5: 9070 XT BF16 (focus) odd sizes: NN timed 3 reps at 4097, 8191, 10000; grade at 4097 vs fp64. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n in (4097,8191,10000):
    try:
        a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
        _=a@b; torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(3): c=a@b
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
        print(f"RUNS 9070xt bf16 NN {n}^3 odd-size: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
        del a,b,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 odd-size {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
try:
    n=4097; a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
    ref=a.double()@b.double(); c=a.bfloat16()@b.bfloat16()
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS 9070xt bf16 grade {n}^3 odd-size: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 grade 4097: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
