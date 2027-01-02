#!/usr/bin/env python3
"""Lane AK3: 5700 XT/iGPU emulation-track integer depth: int8/int4 symmetric emulation graded 4096 vs fp64 (native WONT on record). Full-grid run."""
import time, torch
cells=0
def qsym(x, bits):
    hi=2**(bits-1)-1; m=x.abs().max().clamp(min=1e-8); s=m/hi
    return torch.clamp(torch.round(x/s), -hi-1, hi)*s
for name, bits in (("int8",8),("int4",4)):
    for mode in ("NN","NT"):
        try:
            n=4096; g=torch.Generator().manual_seed(137)
            a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
            ref=a.double()@(b.double().t() if mode=="NT" else b.double())
            bb=b.t() if mode=="NT" else b
            t0=time.perf_counter(); c=qsym(a,bits)@qsym(bb,bits); secs=time.perf_counter()-t0
            err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            print(f"EMU-RUNS emu-int {name} {mode} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s (5700/iGPU track)", flush=True); cells+=1
            del a,b,ref,c,bb
        except Exception as e:
            print(f"EMU-WONT emu-int {name} {mode} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
