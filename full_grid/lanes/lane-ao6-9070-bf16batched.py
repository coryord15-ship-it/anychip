#!/usr/bin/env python3
"""Lane AO6: 9070 XT BF16 (focus) batched GEMM: bmm 32x2048^3 and 64x1024^3 timed 3 reps, one slice graded vs fp64; plus NN 8192 stability 10 reps (min/max/mean). Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for (batch,n) in ((32,2048),(64,1024)):
    try:
        a=torch.randn(batch,n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(batch,n,n,device=dev,dtype=torch.bfloat16)
        _=torch.bmm(a,b); torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(3): c=torch.bmm(a,b)
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
        print(f"RUNS 9070xt bf16 bmm {batch}x{n}^3: {2.0*batch*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
        del a,b,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 bmm {batch}x{n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
try:
    n=2048; a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
    ref=a.double()@b.double(); c=a.bfloat16()@b.bfloat16()
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS 9070xt bf16 grade {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 grade 2048: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=8192; a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
    _=a@b; torch.cuda.synchronize(); ts=[]
    for _ in range(10):
        t0=time.perf_counter(); c=a@b; torch.cuda.synchronize(); ts.append(2.0*n**3/(time.perf_counter()-t0)/1e12)
    print(f"RUNS 9070xt bf16 NN {n}^3 stability 10 reps: min={min(ts):.2f} max={max(ts):.2f} mean={sum(ts)/len(ts):.2f} TFLOP/s", flush=True); cells+=1
    del a,b,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 stability 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
