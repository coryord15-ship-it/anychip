#!/usr/bin/env python3
"""Lane AE2: CPU GGUF emulation MASSIVE rung: q4_0/q8_0/q4_k graded vs fp64
and timed at 8192^3 (1 rep; the fp32-carrier emu cost at scale is the
finding), plus q2_k/iq4_nl graded at 4096. Same vehicle code as AA5/AB1/AD4.
Full-grid run."""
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
def q_iq4nl(x, blk):
    shp=x.shape; xb=x.reshape(shp[0],shp[1]//blk,blk)
    lv=torch.tensor(IQ4NL,dtype=torch.float32)
    m=xb.abs().max(dim=2,keepdim=True).values.clamp(min=1e-8); s=m/113.0
    idx=(xb/s).unsqueeze(-1).sub(lv).abs().argmin(-1); return (lv[idx]*s).reshape(shp)
for name,q,n in (("q4_0",lambda x:q_sym(x,32,4),8192),("q8_0",lambda x:q_sym(x,32,8),8192),("q4_k",lambda x:q_aff(x,256,4),8192),("q2_k",lambda x:q_aff(x,256,2),4096),("iq4_nl",lambda x:q_iq4nl(x,32),4096)):
    try:
        g=torch.Generator().manual_seed(11)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double()
        t0=time.perf_counter(); c=q(a)@q(b); secs=time.perf_counter()-t0
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS gguf {name} massive {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s eff={2.0*n**3/secs/1e12:.4f} TFLOP/s",flush=True); cells+=1
        del a,b,ref,c
    except Exception as e:
        print(f"EMU-WONT gguf {name} massive {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
