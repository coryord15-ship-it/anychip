#!/usr/bin/env python3
"""Lane AM3: Emulation-track block-scale specials/granularity at 4096: MX-style block32/block16/per-tensor scales graded vs fp64, plus NaN/Inf input propagation count. Full-grid run."""
import torch
cells=0
def qblock(x, bs, levels=15):
    shp=x.shape; xf=x.reshape(-1, bs)
    m=xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8); s=m/(levels/2)
    return (torch.clamp(torch.round(xf/s), -levels//2-1, levels//2)*s).reshape(shp)
def qpertensor(x, levels=15):
    m=x.abs().max().clamp(min=1e-8); s=m/(levels/2)
    return torch.clamp(torch.round(x/s), -levels//2-1, levels//2)*s
for name, fn in (("block32", lambda x: qblock(x,32)), ("block16", lambda x: qblock(x,16)), ("per-tensor", qpertensor)):
    try:
        n=4096; g=torch.Generator().manual_seed(173)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double(); c=fn(a)@fn(b)
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS emu-blockscale {name} {n}^3: mean-rel-err={err:.5f} (5700/iGPU/CPU track)", flush=True); cells+=1
        del a,b,ref,c
    except Exception as e:
        print(f"EMU-WONT emu-blockscale {name} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=1024; a=torch.randn(n,n); b=torch.randn(n,n)
    a[0,0]=float("nan"); a[1,1]=float("inf"); b[2,2]=float("-inf")
    c=qblock(a,32)@qblock(b,32)
    print(f"EMU-RUNS emu-blockscale specials {n}^3: nan_out={torch.isnan(c).sum().item()} inf_out={torch.isinf(c).sum().item()}", flush=True); cells+=1
except Exception as e:
    print(f"EMU-WONT emu-blockscale specials: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
