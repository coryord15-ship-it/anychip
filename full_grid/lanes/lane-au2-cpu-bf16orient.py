#!/usr/bin/env python3
"""Lane AU2: CPU BF16 orientation depth: PRE-CHECK (NN 2048, threads recorded), then NT 12288 chunked row-block timed whole cell, then NT grade 4096 vs fp64. S16: chunked, threads recorded, pre-check first. Full-grid run."""
import time, torch
cells=0
print(f"INFO cpu torch_threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)
try:
    a=torch.randn(2048,2048,dtype=torch.bfloat16); b=torch.randn(2048,2048,dtype=torch.bfloat16)
    t0=time.perf_counter(); c=a@b; s=time.perf_counter()-t0
    print(f"RUNS cpu bf16 PRECHECK NN 2048^3: {2.0*2048**3/s/1e12:.4f} TFLOP/s ({s:.3f}s) threads={torch.get_num_threads()}", flush=True); cells+=1
    del a,b,c
except Exception as e:
    print(f"WONT cpu bf16 PRECHECK 2048: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=12288; rb=2048
    a=torch.randn(n,n,dtype=torch.bfloat16); b=torch.randn(n,n,dtype=torch.bfloat16); bb=b.t().contiguous()
    tot=0.0
    for j in range(n//rb):
        t0=time.perf_counter(); c=a[j*rb:(j+1)*rb]@bb; s=time.perf_counter()-t0; tot+=s
        print(f"RUNS cpu bf16 NT {n}^3 chunk{j}: {2.0*rb*n*n/s/1e12:.4f} TFLOP/s ({s:.2f}s)", flush=True)
        del c
    print(f"RUNS cpu bf16 NT {n}^3 chunked-total: {2.0*n**3/tot/1e12:.4f} TFLOP/s ({tot:.1f}s, {n//rb} chunks) threads={torch.get_num_threads()}", flush=True); cells+=1
    del a,b,bb
except Exception as e:
    print(f"WONT cpu bf16 NT 12288 chunked: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=4096; g=torch.Generator().manual_seed(431)
    a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
    ref=a.double()@b.double().t(); c=a.bfloat16()@(b.bfloat16().t().contiguous())
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS cpu bf16 NT grade {n}^3: mean-rel-err={err:.6f} threads={torch.get_num_threads()}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"WONT cpu bf16 NT grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
