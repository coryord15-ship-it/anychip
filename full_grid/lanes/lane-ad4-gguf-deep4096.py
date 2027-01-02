#!/usr/bin/env python3
"""Lane AD4: GGUF vehicle deep at 4096 - six representative types (q4_0, q8_0, q4_k, q2_k, iq4_nl, tq1_0) graded vs fp64 at 4096, plus the rotation axis (norot/rot sign-flip) graded at 2048 for q4_0 and q4_k. Same vehicle code and disclosures as lanes AA5/AB1. Full-grid run."""
import time, torch
cells=0
IQ4NL=[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]
def q_sym(x, blk, bits):
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//blk,blk); hi=2**(bits-1)-1
    m=xb.abs().max(dim=2,keepdim=True).values.clamp(min=1e-8); s=m/hi
    return (torch.clamp(torch.round(xb/s),-hi-1,hi)*s).reshape(shp)
def q_aff(x, blk, bits):
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//blk,blk); hi=2**bits-1
    mn=xb.min(dim=2,keepdim=True).values; mx=xb.max(dim=2,keepdim=True).values
    s=((mx-mn)/hi).clamp(min=1e-8)
    return (torch.clamp(torch.round((xb-mn)/s),0,hi)*s+mn).reshape(shp)
def q_tern(x, blk):
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//blk,blk)
    m=xb.abs().mean(dim=2,keepdim=True).clamp(min=1e-8)
    return (torch.clamp(torch.round(xb/m),-1,1)*m).reshape(shp)
def q_iq4nl(x, blk):
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//blk,blk)
    lv=torch.tensor(IQ4NL,dtype=torch.float32)
    m=xb.abs().max(dim=2,keepdim=True).values.clamp(min=1e-8); s=m/113.0
    idx=(xb/s).unsqueeze(-1).sub(lv).abs().argmin(-1); return (lv[idx]*s).reshape(shp)
TYPES=[("q4_0",lambda x:q_sym(x,32,4)),("q8_0",lambda x:q_sym(x,32,8)),("q4_k",lambda x:q_aff(x,256,4)),("q2_k",lambda x:q_aff(x,256,2)),("iq4_nl",lambda x:q_iq4nl(x,32)),("tq1_0",lambda x:q_tern(x,256))]
for name,q in TYPES:
    try:
        n=4096; g=torch.Generator().manual_seed(5)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double(); t0=time.perf_counter(); c=q(a)@q(b); secs=time.perf_counter()-t0
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS gguf {name} deep {n}^3: mean-rel-err={err:.5f} emu-time={secs:.2f}s",flush=True); cells+=1
    except Exception as e: print(f"EMU-WONT gguf {name} deep 4096^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
for name,q in [("q4_0",lambda x:q_sym(x,32,4)),("q4_k",lambda x:q_aff(x,256,4))]:
    try:
        n=2048; g=torch.Generator().manual_seed(7)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5; ref=a.double()@b.double()
        for mode in ("norot","rot"):
            aa,bb=a,b
            if mode=="rot":
                sgn=torch.where(torch.rand(n,generator=g)>0.5,1.0,-1.0); aa=a*sgn.unsqueeze(0); bb=b*sgn.unsqueeze(1)
            c=q(aa)@q(bb); err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            print(f"EMU-RUNS gguf {name} rotation {mode} {n}^3: mean-rel-err={err:.5f}",flush=True); cells+=1
    except Exception as e: print(f"EMU-WONT gguf {name} rotation: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
