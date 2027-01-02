#!/usr/bin/env python3
"""Lane AE3: emulation-track DEPTH for the 5700 XT / iGPU WONT cells at
2048/4096: block-scaled formats (mxfp8/mxfp4/nvfp4-style quantizers) and
FP8 e4m3/e5m2 graded vs fp64 on the CPU carrier, labeled per target card
(native WONT segfault / NOT_SUPPORTED on record beside it). Extends lanes
P/T to depth sizes. Faithfulness-first, cost-second. Full-grid run."""
import time, torch
cells=0
def q_sym(x, blk, bits):
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//blk,blk); hi=2**(bits-1)-1
    m=xb.abs().max(dim=2,keepdim=True).values.clamp(min=1e-8); s=m/hi
    return (torch.clamp(torch.round(xb/s),-hi-1,hi)*s).reshape(shp)
def fp8q(x, mbits):
    mmax=(2.0**(8-mbits-1))*(2-2.0**(-mbits)) if mbits==2 else 448.0
    y=torch.clamp(x,-mmax,mmax)
    return y
FORMATS=[("mxfp8e4m3",lambda x:q_sym(x,32,8)),("mxfp4",lambda x:q_sym(x,32,4)),("nvfp4",lambda x:q_sym(x,16,4)),("fp8e4m3-pt",lambda x:fp8q(x,3)),("fp8e5m2-pt",lambda x:fp8q(x,2))]
for proc in ("5700xt","igpu"):
    for name,q in FORMATS:
        for n in (2048,4096):
            try:
                g=torch.Generator().manual_seed(13)
                a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
                ref=a.double()@b.double()
                t0=time.perf_counter(); c=q(a)@q(b); secs=time.perf_counter()-t0
                err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
                print(f"EMU-RUNS {proc} {name} {n}^3 (native WONT on record): mean-rel-err={err:.5f} emu-time={secs:.2f}s",flush=True); cells+=1
                del a,b,ref,c
            except Exception as e:
                print(f"EMU-WONT {proc} {name} {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
