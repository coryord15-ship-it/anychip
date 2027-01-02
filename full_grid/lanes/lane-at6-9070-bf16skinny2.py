#!/usr/bin/env python3
"""Lane AT6: 9070 XT BF16 skinny/tall timed shapes (blocked 5 reps): 1024x16384x1024, 16384x1024x16384, 4096x32768x4096, 8192x8192x1024 (long-N), plus grade of the first. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for (m,k,n) in ((1024,16384,1024),(16384,1024,16384),(4096,32768,4096),(8192,1024,8192)):
    try:
        a=torch.randn(m,k,device=dev,dtype=torch.bfloat16); b=torch.randn(k,n,device=dev,dtype=torch.bfloat16)
        _=a@b; torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(5): c=a@b
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
        print(f"RUNS 9070xt bf16 skinny {m}x{k}x{n}: {2.0*m*k*n/secs/1e12:.3f} TFLOP/s ({secs:.3f}s/rep, 5 reps)", flush=True); cells+=1
        del a,b,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 skinny {m}x{k}x{n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
try:
    m,k,n=1024,16384,1024; a=torch.randn(m,k,device=dev)*0.5; b=torch.randn(k,n,device=dev)*0.5
    ref=a.double()@b.double(); c=a.bfloat16()@b.bfloat16()
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS 9070xt bf16 skinny grade {m}x{k}x{n}: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 skinny grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
