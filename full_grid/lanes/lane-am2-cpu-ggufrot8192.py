#!/usr/bin/env python3
"""Lane AM2: CPU GGUF rotation at 8192: q4_0/q8_0/q4_1-style quant rotation vs no-rotation graded vs fp64. Full-grid run."""
import time, torch
cells=0
def qsym(x, bits):
    hi=2**(bits-1)-1; m=x.abs().max().clamp(min=1e-8); s=m/hi
    return torch.clamp(torch.round(x/s), -hi-1, hi)*s
def rot(x):
    y=x.clone(); y[::2, ::2]=-y[::2, ::2]; y[1::2, 1::2]=-y[1::2, 1::2]; return y
for name, bits in (("q4_0-style",4),("q8_0-style",8),("q4_1-style",4)):
    for r in (False, True):
        try:
            n=8192; g=torch.Generator().manual_seed(167)
            a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
            ref=a.double()@b.double()
            aa=rot(a) if r else a; bb=rot(b) if r else b
            t0=time.perf_counter(); c=qsym(aa,bits)@qsym(bb,bits); secs=time.perf_counter()-t0
            if r: c=rot(c)
            err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            print(f"EMU-RUNS cpu-ggufrot {name} rot={r} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s", flush=True); cells+=1
            del a,b,ref,c,aa,bb
        except Exception as e:
            print(f"EMU-WONT cpu-ggufrot {name} rot={r} 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
