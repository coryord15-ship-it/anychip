#!/usr/bin/env python3
"""Lane AJ2: CPU sub-4 massive: int2/int3/e2m1-style emulation graded at 8192 vs fp64. Full-grid run."""
import time, torch
cells=0
def qsym(x, bits):
    hi=2**(bits-1)-1; m=x.abs().max().clamp(min=1e-8); s=m/hi
    return torch.clamp(torch.round(x/s), -hi-1, hi)*s
for name, bits in (("int2",2),("int3",3),("e2m1-style",2)):
    try:
        n=8192; g=torch.Generator().manual_seed(109)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double()
        t0=time.perf_counter(); c=qsym(a,bits)@qsym(b,bits); secs=time.perf_counter()-t0
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS cpu-sub4 {name} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s eff={2.0*n**3/secs/1e12:.4f} TFLOP/s", flush=True); cells+=1
        del a,b,ref,c
    except Exception as e:
        print(f"EMU-WONT cpu-sub4 {name} 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
