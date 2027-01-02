#!/usr/bin/env python3
"""Lane AP6: CPU BF16 (focus) rectangular GEMMs timed 1 rep (8192x2048x8192, 2048x8192x2048, 16384x1024x16384 skinny - the AO2 shape family on CPU) + rect grade 2048x512x2048 vs fp64. Thread behavior recorded (S16.3). Full-grid run."""
import time, torch
cells=0
print(f"INFO cpu torch_threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)
for (m,k,n) in ((8192,2048,8192),(2048,8192,2048),(16384,1024,16384)):
    try:
        a=torch.randn(m,k,dtype=torch.bfloat16); b=torch.randn(k,n,dtype=torch.bfloat16)
        t0=time.perf_counter(); c=a@b; secs=time.perf_counter()-t0
        print(f"RUNS cpu bf16 rect {m}x{k}x{n}: {2.0*m*k*n/secs/1e12:.4f} TFLOP/s ({secs:.1f}s, 1 rep)", flush=True); cells+=1
        del a,b,c
    except Exception as e:
        print(f"WONT cpu bf16 rect {m}x{k}x{n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    m,k,n=2048,512,2048; a=torch.randn(m,k)*0.5; b=torch.randn(k,n)*0.5
    ref=a.double()@b.double(); c=a.bfloat16()@b.bfloat16()
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS cpu bf16 rect grade {m}x{k}x{n}: mean-rel-err={err:.6f}", flush=True); cells+=1
except Exception as e:
    print(f"WONT cpu bf16 rect grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
