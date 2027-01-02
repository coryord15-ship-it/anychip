#!/usr/bin/env python3
"""Lane AB5: CPU FP8 emulation deep - e4m3/e5m2 quantize in fp32, GEMM on CPU: graded vs fp64 at 2048, timed at 4096, and one timed 8192 cell for e4m3 (the CPU massive rung for FP8; death/pace at scale is part of the result). Full-grid run."""
import time, torch
cells=0
for dn in ("float8_e4m3fn","float8_e5m2"):
    dt=getattr(torch,dn)
    try:
        n=2048; g=torch.Generator().manual_seed(5)
        a=torch.randn(n,n,generator=g)*0.1; b=torch.randn(n,n,generator=g)*0.1
        ref=a.double()@b.double(); t0=time.perf_counter(); c=a.to(dt).float()@(b.to(dt).float().t()); secs=time.perf_counter()-t0
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS cpu fp8 {dn} errgrade {n}^3: mean-rel-err={err:.5f} emu-time={secs:.2f}s",flush=True); cells+=1
    except Exception as e: print(f"EMU-WONT cpu fp8 {dn} errgrade 2048^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
    try:
        n=4096; a=torch.randn(n,n)*0.1; b=torch.randn(n,n)*0.1
        qa=a.to(dt).float(); qb=b.to(dt).float()
        t0=time.perf_counter(); c=qa@qb; secs=time.perf_counter()-t0
        print(f"EMU-RUNS cpu fp8 {dn} timing {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s (fp32 carrier, 1 rep)",flush=True); cells+=1
    except Exception as e: print(f"EMU-WONT cpu fp8 {dn} timing 4096^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
try:
    n=8192; dt=torch.float8_e4m3fn
    a=torch.randn(n,n)*0.1; b=torch.randn(n,n)*0.1
    qa=a.to(dt).float(); qb=b.to(dt).float()
    t0=time.perf_counter(); c=qa@qb; secs=time.perf_counter()-t0
    print(f"EMU-RUNS cpu fp8 float8_e4m3fn timing {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s (fp32 carrier, 1 rep)",flush=True); cells+=1
except Exception as e: print(f"EMU-WONT cpu fp8 float8_e4m3fn timing 8192^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
