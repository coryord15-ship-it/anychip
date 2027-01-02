#!/usr/bin/env python3
"""Lane AJ5: FP8 scale-granularity depth (CPU emu): e4m3 per-tensor vs per-row vs block32 scales graded at 4096 vs fp64. Full-grid run."""
import time, torch
cells=0
def q_fp8(x, mode):
    hi=448.0
    if mode=="per-tensor":
        s=(x.abs().max()/hi).clamp(min=1e-8); return (torch.clamp(x/s,-hi,hi).to(torch.float8_e4m3fn).float())*s
    if mode=="per-row":
        s=(x.abs().amax(dim=1,keepdim=True)/hi).clamp(min=1e-8); return (torch.clamp(x/s,-hi,hi).to(torch.float8_e4m3fn).float())*s
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//32,32)
    s=(xb.abs().amax(dim=2,keepdim=True)/hi).clamp(min=1e-8)
    return ((torch.clamp(xb/s,-hi,hi).to(torch.float8_e4m3fn).float())*s).reshape(shp)
for mode in ("per-tensor","per-row","block32"):
    try:
        n=4096; g=torch.Generator().manual_seed(127)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double()
        t0=time.perf_counter(); c=q_fp8(a,mode)@q_fp8(b,mode); secs=time.perf_counter()-t0
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS fp8-scalegran e4m3 {mode} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s", flush=True); cells+=1
        del a,b,ref,c
    except Exception as e:
        print(f"EMU-WONT fp8-scalegran e4m3 {mode} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
