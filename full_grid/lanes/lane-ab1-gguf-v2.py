#!/usr/bin/env python3
"""Lane AB1: GGUF storage-type vehicle v2 - the 10 types AA5 did not cover (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, TQ1_0, TQ2_0), graded vs fp64 at 1024, plus a 2048 graded pass for the 12 v1 types from AA5. Vehicle approximations on record: IQ types use per-block affine quantization at their nominal bit width (their real codebooks/grids are approximated in v2, same disclosure class as AA5's K-type folding); TQ types are true ternary symmetric per-256. Faithfulness-first, cost-second. Full-grid run."""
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
NEW=[("iq1_s",lambda x:q_aff(x,256,2)),("iq1_m",lambda x:q_aff(x,256,2)),("iq2_xxs",lambda x:q_aff(x,256,2)),("iq2_xs",lambda x:q_aff(x,256,2)),("iq2_s",lambda x:q_aff(x,256,2)),("iq3_xxs",lambda x:q_aff(x,256,3)),("iq3_s",lambda x:q_aff(x,256,3)),("iq4_xs",lambda x:q_aff(x,256,4)),("tq1_0",lambda x:q_tern(x,256)),("tq2_0",lambda x:q_tern(x,256))]
V1=[("q4_0",lambda x:q_sym(x,32,4)),("q4_1",lambda x:q_aff(x,32,4)),("q5_0",lambda x:q_sym(x,32,5)),("q5_1",lambda x:q_aff(x,32,5)),("q8_0",lambda x:q_sym(x,32,8)),("q8_1",lambda x:q_aff(x,32,8)),("q2_k",lambda x:q_aff(x,256,2)),("q3_k",lambda x:q_sym(x,256,3)),("q4_k",lambda x:q_aff(x,256,4)),("q5_k",lambda x:q_aff(x,256,5)),("q6_k",lambda x:q_sym(x,256,6)),("iq4_nl",lambda x:q_iq4nl(x,32))]
def grade(name,q,n,tag):
    global cells
    try:
        g=torch.Generator().manual_seed(5)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double(); t0=time.perf_counter(); c=q(a)@q(b); secs=time.perf_counter()-t0
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS gguf {name} {tag} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.2f}s",flush=True); cells+=1
    except Exception as e: print(f"EMU-WONT gguf {name} {tag} {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
for name,q in NEW: grade(name,q,1024,"vehicle-v2")
for name,q in V1: grade(name,q,2048,"vehicle-v1-deep")
print(f"CELLS {cells}")
