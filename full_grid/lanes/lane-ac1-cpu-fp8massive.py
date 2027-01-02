#!/usr/bin/env python3
"""Lane AC1: CPU FP8 emulation massive rung - e4m3 quantize in fp32, GEMM on CPU at 16384^3, 1 rep timed (the top of the CPU FP8 size ladder; AB5 reached 8192). Also an e5m2 12288^3 timed cell. Pace/death at scale is part of the result. Full-grid run."""
import time, torch
cells=0
try:
    n=16384; dt=torch.float8_e4m3fn
    a=torch.randn(n,n)*0.1; b=torch.randn(n,n)*0.1
    qa=a.to(dt).float(); qb=b.to(dt).float()
    del a,b
    t0=time.perf_counter(); c=qa@qb; secs=time.perf_counter()-t0
    print(f"EMU-RUNS cpu fp8 float8_e4m3fn timing {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s (fp32 carrier, 1 rep, {secs:.1f}s)",flush=True); cells+=1
    del qa,qb,c
except Exception as e: print(f"EMU-WONT cpu fp8 float8_e4m3fn timing 16384^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
try:
    n=12288; dt=torch.float8_e5m2
    a=torch.randn(n,n)*0.1; b=torch.randn(n,n)*0.1
    qa=a.to(dt).float(); qb=b.to(dt).float()
    del a,b
    t0=time.perf_counter(); c=qa@qb; secs=time.perf_counter()-t0
    print(f"EMU-RUNS cpu fp8 float8_e5m2 timing {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s (fp32 carrier, 1 rep, {secs:.1f}s)",flush=True); cells+=1
except Exception as e: print(f"EMU-WONT cpu fp8 float8_e5m2 timing 12288^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
