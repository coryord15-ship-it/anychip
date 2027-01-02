#!/usr/bin/env python3
"""Lane AK4: Block-scale rotation axis: e4m3 block32 scales with vs without rotation graded 4096 vs fp64 (CPU emu). Full-grid run."""
import time, torch
cells=0
def q_fp8_block(x):
    hi=448.0; shp=x.shape; xb=x.reshape(shp[0],shp[1]//32,32)
    s=(xb.abs().amax(dim=2,keepdim=True)/hi).clamp(min=1e-8)
    return ((torch.clamp(xb/s,-hi,hi).to(torch.float8_e4m3fn).float())*s).reshape(shp)
def rot(x):
    y=x.clone(); y[::2, ::2]=-y[::2, ::2]; y[1::2, 1::2]=-y[1::2, 1::2]; return y
for r in (False, True):
    try:
        n=4096; g=torch.Generator().manual_seed(139)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double()
        aa=rot(a) if r else a; bb=rot(b) if r else b
        t0=time.perf_counter(); c=q_fp8_block(aa)@q_fp8_block(bb); secs=time.perf_counter()-t0
        if r: c=rot(c)
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS blockscale-rot e4m3-block32 rot={r} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s", flush=True); cells+=1
        del a,b,ref,c,aa,bb
    except Exception as e:
        print(f"EMU-WONT blockscale-rot e4m3-block32 rot={r} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
