#!/usr/bin/env python3
"""Lane AO5: CPU BF16 (focus) long-K: grade (2048x32768)@(32768x2048) vs fp64, timed (8192x32768)@(32768x8192) and (4096x65536)@(65536x4096) 1 rep. Thread behavior recorded. Full-grid run."""
import time, torch
cells=0
print(f"INFO cpu torch_threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)
try:
    m,k,n=2048,32768,2048; a=torch.randn(m,k)*0.1; b=torch.randn(k,n)*0.1
    ref=a.double()@b.double(); c=a.bfloat16()@b.bfloat16()
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS cpu bf16 longK grade {m}x{k}x{n}: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"WONT cpu bf16 longK grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
for (m,k,n) in ((8192,32768,8192),(4096,65536,4096)):
    try:
        a=torch.randn(m,k,dtype=torch.bfloat16); b=torch.randn(k,n,dtype=torch.bfloat16)
        t0=time.perf_counter(); c=a@b; secs=time.perf_counter()-t0
        print(f"RUNS cpu bf16 longK {m}x{k}x{n}: {2.0*m*k*n/secs/1e12:.4f} TFLOP/s ({secs:.1f}s, 1 rep)", flush=True); cells+=1
        del a,b,c
    except Exception as e:
        print(f"WONT cpu bf16 longK {m}x{k}x{n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
