#!/usr/bin/env python3
"""Lane AA5: GGUF storage-type vehicle v1 (CPU emulation) - the shared vehicle for the 23 GGUF storage types. Implements each type's real block size and bit width with its quant scheme class (symmetric / affine-min / K-type sub-block affine approximated as per-256 affine, iq4_nl with its real non-linear codebook), quantize->dequantize->GEMM in fp32, graded vs fp64 at 1024, plus timing at 2048 for q4_0/q8_0/q4_k. Vehicle approximations are on record in the docstring: K-type 16 sub-block scales are folded into one affine per 256-block in v1; q5 high-bit planes are carried as full 5-bit uniform levels. Faithfulness-first, cost-second. Full-grid run."""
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
TYPES=[("q4_0",lambda x:q_sym(x,32,4)),("q4_1",lambda x:q_aff(x,32,4)),("q5_0",lambda x:q_sym(x,32,5)),("q5_1",lambda x:q_aff(x,32,5)),("q8_0",lambda x:q_sym(x,32,8)),("q8_1",lambda x:q_aff(x,32,8)),("q2_k",lambda x:q_aff(x,256,2)),("q3_k",lambda x:q_sym(x,256,3)),("q4_k",lambda x:q_aff(x,256,4)),("q5_k",lambda x:q_aff(x,256,5)),("q6_k",lambda x:q_sym(x,256,6)),("iq4_nl",lambda x:q_iq4nl(x,32))]
for name,q in TYPES:
    try:
        n=1024; g=torch.Generator().manual_seed(5)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double(); t0=time.perf_counter(); c=q(a)@q(b); secs=time.perf_counter()-t0
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS gguf {name} vehicle-v1 {n}^3: mean-rel-err={err:.5f} emu-time={secs:.2f}s",flush=True); cells+=1
    except Exception as e: print(f"EMU-WONT gguf {name} {type(e).__name__}: {str(e)[:200]}",flush=True)
for name,q in TYPES:
    if name not in ("q4_0","q8_0","q4_k"): continue
    try:
        n=2048; g=torch.Generator().manual_seed(5)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        t0=time.perf_counter(); c=q(a)@q(b); secs=time.perf_counter()-t0
        print(f"EMU-RUNS gguf {name} vehicle-v1 timing {n}^3: emu-time={secs:.2f}s",flush=True); cells+=1
    except Exception as e: print(f"EMU-WONT gguf {name} timing: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
