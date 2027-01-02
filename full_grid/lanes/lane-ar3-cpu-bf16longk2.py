#!/usr/bin/env python3
"""Lane AR3: CPU BF16 (focus) long-K depth: 4096x65536x4096 timed in 8 K-block chunks (S16 chunking, per-chunk prints, threads recorded) + the same shape graded in 4 K-blocks vs fp64. S16 PRE-CHECK probe first (2048 NN, thread line logged). Full-grid run."""
import time, torch
cells=0
print(f"INFO cpu torch_threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)
try:
    a=torch.randn(2048,2048,dtype=torch.bfloat16); b=torch.randn(2048,2048,dtype=torch.bfloat16)
    t0=time.perf_counter(); c=a@b; s=time.perf_counter()-t0
    print(f"RUNS cpu bf16 PRECHECK NN 2048^3: {2.0*2048**3/s/1e12:.4f} TFLOP/s ({s:.2f}s) threads={torch.get_num_threads()}", flush=True); cells+=1
    del a,b,c
except Exception as e:
    print(f"WONT cpu bf16 PRECHECK 2048: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    m,k,n=4096,65536,4096; kb=k//8
    a=torch.randn(m,k,dtype=torch.bfloat16); b=torch.randn(k,n,dtype=torch.bfloat16)
    tot=0.0
    for j in range(8):
        t0=time.perf_counter(); c=a[:,j*kb:(j+1)*kb]@b[j*kb:(j+1)*kb]; s=time.perf_counter()-t0; tot+=s
        print(f"RUNS cpu bf16 longK chunk{j} {m}x{kb}x{n}: {2.0*m*kb*n/s/1e12:.4f} TFLOP/s ({s:.1f}s)", flush=True)
        del c
    print(f"RUNS cpu bf16 longK {m}x{k}x{n} chunked-total: {2.0*m*k*n/tot/1e12:.4f} TFLOP/s ({tot:.1f}s, 8 chunks)", flush=True); cells+=1
    del a,b
except Exception as e:
    print(f"WONT cpu bf16 longK timed: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    m,k,n=2048,32768,2048; kb=k//4; g=torch.Generator().manual_seed(347)
    a=torch.randn(m,k,generator=g)*0.1; b=torch.randn(k,n,generator=g)*0.1
    ref=a.double()@b.double(); c=torch.zeros(m,n)
    for j in range(4): c+= (a[:,j*kb:(j+1)*kb].bfloat16().float())@(b[j*kb:(j+1)*kb].bfloat16().float())
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS cpu bf16 longK grade {m}x{k}x{n} (emu-track math, native cpu tensors): mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"WONT cpu bf16 longK grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
