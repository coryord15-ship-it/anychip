#!/usr/bin/env python3
"""Lane AJ1: GGUF rotation depth: q4_0/q8_0 rotation vs no-rotation graded at 4096 vs fp64. Full-grid run."""
import time, torch
cells=0
def qgguf(x, bits):
    hi=2**(bits-1)-1; m=x.abs().max().clamp(min=1e-8); sc=m/hi
    return torch.clamp(torch.round(x/sc), -hi-1, hi)*sc
def rot(x):
    y=x.clone(); y[::2, ::2]=-y[::2, ::2]; y[1::2, 1::2]=-y[1::2, 1::2]; return y
for name, bits in (("q4_0-style",4),("q8_0-style",8)):
    for r in (False, True):
        try:
            n=4096; g=torch.Generator().manual_seed(107)
            a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
            ref=a.double()@b.double()
            aa=rot(a) if r else a; bb=rot(b) if r else b
            t0=time.perf_counter(); c=qgguf(aa,bits)@qgguf(bb,bits); secs=time.perf_counter()-t0
            if r: c=rot(c)
            err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            print(f"EMU-RUNS gguf {name} rot={r} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s", flush=True); cells+=1
            del a,b,ref,c,aa,bb
        except Exception as e:
            print(f"EMU-WONT gguf {name} rot={r} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
