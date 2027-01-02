#!/usr/bin/env python3
"""Lane AL2: CPU odd-split emulation top rung: E1M6/E2M5/E3M4/E6M1-style mantissa truncation graded 8192 vs fp64, timed 16384. Full-grid run."""
import time, torch
cells=0
def trunc_mant(x, mbits):
    xi=x.view(torch.int32); mask=(-1 << (23-mbits)) & 0xFFFFFFFF
    return (xi & mask).view(torch.float32)
for name, mb in (("E1M6",6),("E2M5",5),("E3M4",4),("E6M1",1)):
    try:
        n=8192; g=torch.Generator().manual_seed(151)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double()
        c=trunc_mant(a,mb)@trunc_mant(b,mb)
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        del a,b,ref,c
        n=16384; a=torch.randn(n,n)*0.5; b=torch.randn(n,n)*0.5
        t0=time.perf_counter(); c=trunc_mant(a,mb)@trunc_mant(b,mb); secs=time.perf_counter()-t0
        print(f"EMU-RUNS cpu-oddsplit {name} 16384^3: emu-time={secs:.1f}s eff={2.0*n**3/secs/1e12:.4f} TFLOP/s grade8192 mean-rel-err={err:.6f}", flush=True); cells+=1
        del a,b,c
    except Exception as e:
        print(f"EMU-WONT cpu-oddsplit {name}: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
