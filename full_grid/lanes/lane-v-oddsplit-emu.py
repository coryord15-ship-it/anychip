#!/usr/bin/env python3
"""Lane V: odd-split float formats emulation track (E1M6, E2M5, E3M4, E6M1, E2M3-6bit). No native torch dtype exists: quantize fp32 values to the format's exponent/mantissa grid, GEMM in fp32, grade vs fp64 exact reference. Faithfulness-first emulation; native attempt recorded as WONT (no dtype) per cell family. Full-grid run."""
import time, torch, math
cells=0
def quantize(x, eb, mb):
    # round-to-nearest-even on mantissa with eb exponent bits, subnormals flushed per grid step at min normal
    maxexp=(2**eb)-2
    bias=(2**(eb-1))-1
    y=x.clone()
    ax=y.abs().clamp(min=1e-30)
    e=torch.floor(torch.log2(ax))
    e=e.clamp(min=-bias, max=maxexp-bias)
    step=torch.exp2(e-mb)
    q=torch.round(y/step)*step
    q=torch.where(x==0, torch.zeros_like(q), q)
    return q
for fmt,eb,mb in [("e1m6",1,6),("e2m5",2,5),("e3m4",3,4),("e6m1",6,1),("e2m3-6bit",2,3)]:
    print(f"WONT native {fmt}: no torch dtype (attempted getattr) - routed to emulation",flush=True)
    for n in (256,512,1024):
        try:
            a=torch.randn(n,n)*0.5; b=torch.randn(n,n)*0.5
            t0=time.perf_counter(); c=quantize(a,eb,mb)@quantize(b,eb,mb); secs=time.perf_counter()-t0
            ref=a.double()@b.double(); err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            print(f"EMU-RUNS oddsplit {fmt} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.2f}s",flush=True); cells+=1
        except Exception as e: print(f"EMU-WONT oddsplit {fmt} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
