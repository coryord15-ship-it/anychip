#!/usr/bin/env python3
"""Lane AJ4: 5700 XT/iGPU emulation-track float specials at 4096: fp16/bf16 NaN/Inf propagation graded (native WONT on record). Full-grid run."""
import time, torch
cells=0
def emu(x, dt):
    if dt==torch.float16: return x.half().float()
    if dt==torch.bfloat16: return x.bfloat16().float()
    return x
for dn, dt in (("fp16",torch.float16),("bf16",torch.bfloat16)):
    for special in ("nan-row","inf-row","mixed"):
        try:
            n=4096; g=torch.Generator().manual_seed(113)
            a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
            if special=="nan-row": a[0,:]=float("nan")
            elif special=="inf-row": a[0,:]=float("inf")
            else: a[0,0]=float("nan"); a[1,0]=float("inf")
            t0=time.perf_counter(); c=emu(a,dt)@emu(b,dt); secs=time.perf_counter()-t0
            nans=int(torch.isnan(c).sum().item()); infs=int(torch.isinf(c).sum().item())
            print(f"EMU-RUNS emu-specials {dn} {special} {n}^3: nan={nans} inf={infs} emu-time={secs:.1f}s (5700/iGPU track)", flush=True); cells+=1
            del a,b,c
        except Exception as e:
            print(f"EMU-WONT emu-specials {dn} {special} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
