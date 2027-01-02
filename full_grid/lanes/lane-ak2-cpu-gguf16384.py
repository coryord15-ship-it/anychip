#!/usr/bin/env python3
"""Lane AK2: CPU GGUF massive round 2: q4_0/q8_0-style emulation graded 8192, timed 16384. Full-grid run."""
import time, torch
cells=0
def qgguf(x, bits):
    hi=2**(bits-1)-1; m=x.abs().max().clamp(min=1e-8); sc=m/hi
    return torch.clamp(torch.round(x/sc), -hi-1, hi)*sc
for name, bits in (("q4_0-style",4),("q8_0-style",8)):
    try:
        n=8192; g=torch.Generator().manual_seed(131)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double()
        c=qgguf(a,bits)@qgguf(b,bits)
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        del a,b,ref,c
        n=16384; a=torch.randn(n,n)*0.5; b=torch.randn(n,n)*0.5
        t0=time.perf_counter(); c=qgguf(a,bits)@qgguf(b,bits); secs=time.perf_counter()-t0
        print(f"EMU-RUNS cpu-gguf {name} 16384^3: emu-time={secs:.1f}s eff={2.0*n**3/secs/1e12:.4f} TFLOP/s grade8192 mean-rel-err={err:.5f}", flush=True); cells+=1
        del a,b,c
    except Exception as e:
        print(f"EMU-WONT cpu-gguf {name}: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
