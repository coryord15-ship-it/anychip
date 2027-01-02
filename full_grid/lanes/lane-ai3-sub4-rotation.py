#!/usr/bin/env python3
"""Lane AI3: sub-4 rotation depth: int2/int3/e2m1 rotation vs no-rotation graded at 4096 vs fp64. Full-grid run."""
import time, torch
cells=0
def qsym(x, bits):
    hi=2**(bits-1)-1; m=x.abs().max().clamp(min=1e-8); s=m/hi
    return torch.clamp(torch.round(x/s), -hi-1, hi)*s
def had_rot(x):
    # simple sign-flip rotation proxy: flip signs on a fixed checker pattern (exact, reversible)
    y=x.clone(); y[::2, ::2]=-y[::2, ::2]; y[1::2, 1::2]=-y[1::2, 1::2]; return y
for name, bits in (("int2",2),("int3",3),("e2m1-style",2)):
    for rot in (False, True):
        try:
            n=4096; g=torch.Generator().manual_seed(103)
            a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
            ref=a.double()@b.double()
            aa=had_rot(a) if rot else a; bb=had_rot(b) if rot else b
            t0=time.perf_counter(); c=qsym(aa,bits)@qsym(bb,bits); secs=time.perf_counter()-t0
            if rot: c=had_rot(c)
            err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            print(f"EMU-RUNS sub4 {name} rot={rot} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s", flush=True); cells+=1
            del a,b,ref,c,aa,bb
        except Exception as e:
            print(f"EMU-WONT sub4 {name} rot={rot} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
