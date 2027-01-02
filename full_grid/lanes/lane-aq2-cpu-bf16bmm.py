#!/usr/bin/env python3
"""Lane AQ2: CPU BF16 (focus) batched bmm timed+graded and a 2048-row slice of 24576 NN timed (S16: slice, not a whole-cell grade; whole 24576 CPU cell stays owed, ~99 min at measured rates). S16 PRE-CHECK probe first: 2048 NN timed with thread line logged - verdict recorded in the INFO/RUNS lines. Thread behavior recorded (S16.3). Full-grid run."""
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
    a=torch.randn(32,2048,2048,dtype=torch.bfloat16); b=torch.randn(32,2048,2048,dtype=torch.bfloat16)
    t0=time.perf_counter(); c=torch.bmm(a,b); s=time.perf_counter()-t0
    print(f"RUNS cpu bf16 bmm 32x2048^3: {32*2.0*2048**3/s/1e12:.4f} TFLOP/s ({s:.1f}s, 1 rep)", flush=True); cells+=1
    del a,b,c
except Exception as e:
    print(f"WONT cpu bf16 bmm 32x2048: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    g=torch.Generator().manual_seed(331)
    a=torch.randn(32,1024,1024,generator=g)*0.5; b=torch.randn(32,1024,1024,generator=g)*0.5
    ref=a[0].double()@b[0].double(); c=(a.bfloat16()@b.bfloat16())[0] if False else (torch.bmm(a.bfloat16(),b.bfloat16()))[0]
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS cpu bf16 bmm grade slice0 1024^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"WONT cpu bf16 bmm grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=24576; rows=2048
    a=torch.randn(n,n,dtype=torch.bfloat16); b=torch.randn(n,n,dtype=torch.bfloat16)
    t0=time.perf_counter(); c=a[:rows]@b; s=time.perf_counter()-t0
    print(f"RUNS cpu bf16 NN slice rows0-{rows} of {n}^3: {2.0*rows*n*n/s/1e12:.4f} TFLOP/s ({s:.1f}s, slice only)", flush=True); cells+=1
    del a,b,c
except Exception as e:
    print(f"WONT cpu bf16 NN slice 24576: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
