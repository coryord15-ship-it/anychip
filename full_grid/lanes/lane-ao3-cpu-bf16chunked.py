#!/usr/bin/env python3
"""Lane AO3: CPU BF16 (focus) massive 16384 NN in 4 row-block chunks (GRID-RULES S16 chunking: queue breathes between chunks, cell grades whole), thread behavior recorded per S16.3. Full-grid run."""
import time, torch
cells=0
print(f"INFO cpu torch_threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)
try:
    n=16384; chunk=4096; tot=0.0
    a=torch.randn(n,n,dtype=torch.bfloat16); b=torch.randn(n,n,dtype=torch.bfloat16)
    for s in range(0,n,chunk):
        t0=time.perf_counter(); c=a[s:s+chunk]@b; secs=time.perf_counter()-t0; tot+=secs
        print(f"RUNS cpu bf16 chunk rows {s}-{s+chunk} of {n}^3: {secs:.2f}s", flush=True)
        del c
    print(f"RUNS cpu bf16 NN {n}^3 chunked-whole: {2.0*n**3/tot/1e12:.4f} TFLOP/s ({tot:.1f}s total, 4 chunks)", flush=True); cells+=1
    del a,b
except Exception as e:
    print(f"WONT cpu bf16 chunked 16384: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=4096; a=torch.randn(n,n)*0.5; b=torch.randn(n,n)*0.5
    ref=a.double()@b.double(); c=a.bfloat16()@b.bfloat16()
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS cpu bf16 NN grade {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
except Exception as e:
    print(f"WONT cpu bf16 grade 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
