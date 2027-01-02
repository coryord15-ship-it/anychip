#!/usr/bin/env python3
"""Lane AO2: 9070 XT BF16 (focus) rectangular GEMMs: (8192x2048)@(2048x8192), (2048x8192)@(8192x2048), (16384x1024)@(1024x16384), (1024x16384)@(16384x1024) timed 3 reps; first two graded vs fp64 at 2048-scale analogues. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for (m,k,n) in ((2048,512,2048),(512,2048,512)):
    try:
        a=torch.randn(m,k,device=dev)*0.5; b=torch.randn(k,n,device=dev)*0.5
        ref=a.double()@b.double(); c=a.bfloat16()@b.bfloat16()
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"RUNS 9070xt bf16 rect grade {m}x{k}x{n}: mean-rel-err={err:.6f}", flush=True); cells+=1
        del a,b,ref,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 rect grade {m}x{k}x{n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
for (m,k,n) in ((8192,2048,8192),(2048,8192,2048),(16384,1024,16384),(1024,16384,1024)):
    try:
        a=torch.randn(m,k,device=dev,dtype=torch.bfloat16); b=torch.randn(k,n,device=dev,dtype=torch.bfloat16)
        _=a@b; torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(3): c=a@b
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
        print(f"RUNS 9070xt bf16 rect {m}x{k}x{n}: {2.0*m*k*n/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
        del a,b,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 rect {m}x{k}x{n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
