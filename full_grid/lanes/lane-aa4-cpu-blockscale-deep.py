#!/usr/bin/env python3
"""Lane AA4: CPU block-scaled emulation deep - MXFP8 (e4m3/e5m2), MXFP6 e2m3, MXFP4 e2m1, MXINT8 (block 32, shared e8m0 power-of-two scale), NVFP4 (block 16), each at 1024/2048, with and without sign-rotation, graded vs the fp64 layer-0 reference. This is the emulation track for the 5700/iGPU block-scale WONTs and the CPU's own deep lane. Faithfulness-first. Full-grid run."""
import time, torch, math
cells=0
def q_elem(x, kind):
    if kind=="e4m3": return x.to(torch.float8_e4m3fn).float()
    if kind=="e5m2": return x.to(torch.float8_e5m2).float()
    if kind=="int8": return torch.clamp(torch.round(x),-127,127)
    if kind=="e2m3": lv=torch.tensor([0,.25,.5,.75,1,1.25,1.5,1.75,2,2.5,3,3.5,4,5,6,7,0,-.25,-.5,-.75,-1,-1.25,-1.5,-1.75,-2,-2.5,-3,-3.5,-4,-5,-6,-7])
    else: lv=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])
    idx=(x.unsqueeze(-1)-lv).abs().argmin(-1); return lv[idx]
CAP={"e4m3":448.0,"e5m2":57344.0,"int8":127.0,"e2m3":7.0,"e2m1":6.0}
def block_q(x, kind, blk):
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//blk,blk)
    mxv=xb.abs().max(dim=2,keepdim=True).values.clamp(min=1e-8)
    scale=torch.exp2(torch.ceil(torch.log2(mxv/CAP[kind])))
    return (q_elem(xb/scale,kind)*scale).reshape(shp)
FMTS=[("mxfp8-e4m3","e4m3",32),("mxfp8-e5m2","e5m2",32),("mxfp6-e2m3","e2m3",32),("mxfp4-e2m1","e2m1",32),("mxint8","int8",32),("nvfp4-e2m1","e2m1",16)]
for name,kind,blk in FMTS:
    for n in (1024,2048):
        for mode in ("norot","rot"):
            try:
                g=torch.Generator().manual_seed(11)
                a=torch.randn(n,n,generator=g)*0.3; b=torch.randn(n,n,generator=g)*0.3
                ref=a.double()@b.double()
                aa,bb=a,b
                if mode=="rot":
                    sgn=torch.where(torch.rand(n,generator=g)>0.5,1.0,-1.0); aa=a*sgn.unsqueeze(0); bb=b*sgn.unsqueeze(1)
                t0=time.perf_counter(); c=block_q(aa,kind,blk)@block_q(bb,kind,blk); secs=time.perf_counter()-t0
                err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
                print(f"EMU-RUNS cpu blockscale {name} blk{blk} {mode} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.2f}s",flush=True); cells+=1
            except Exception as e: print(f"EMU-WONT cpu blockscale {name} {mode} {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
