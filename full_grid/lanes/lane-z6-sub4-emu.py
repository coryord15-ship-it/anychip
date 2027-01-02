#!/usr/bin/env python3
"""Lane Z6: sub-4-bit + ternary/binary emulation deep (CPU host) - INT4, UINT4, ternary, binary quantize-GEMM graded vs fp64 at 1024/2048, each with and without sign-rotation (the rotation axis at 4 bits and below). Native attempt recorded as WONT (no torch dtype) per family, routed to emulation per the ladder. Faithfulness-first. Full-grid run."""
import time, torch
cells=0
def q_int(x, bits, signed):
    lo=-(2**(bits-1)) if signed else 0; hi=(2**(bits-1))-1 if signed else (2**bits)-1
    s=x.abs().max()/max(abs(lo),hi)
    if s==0: s=torch.tensor(1.0)
    return torch.clamp(torch.round(x/s),lo,hi)*s
def q_tern(x):
    s=x.abs().mean()
    if s==0: s=torch.tensor(1.0)
    return torch.clamp(torch.round(x/s),-1,1)*s
def q_bin(x):
    s=x.abs().mean()
    if s==0: s=torch.tensor(1.0)
    return torch.where(x>=0,s,-s)
fams=[("int4",lambda x: q_int(x,4,True)),("uint4",lambda x: q_int(x,4,False)),("ternary",q_tern),("binary",q_bin)]
for name,q in fams:
    print(f"WONT native {name}: no torch dtype (getattr attempted in census) - routed to emulation",flush=True)
    for n in (1024,2048):
        for mode in ("norot","rot"):
            try:
                g=torch.Generator().manual_seed(11)
                a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
                ref=a.double()@b.double()
                if mode=="rot":
                    sgn=torch.where(torch.rand(n,generator=g)>0.5,1.0,-1.0)
                    aa=a*sgn.unsqueeze(0); bb=b*sgn.unsqueeze(1)
                else: aa,bb=a,b
                t0=time.perf_counter(); c=q(aa)@q(bb); secs=time.perf_counter()-t0
                err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
                print(f"EMU-RUNS sub4 {name} {mode} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.2f}s",flush=True); cells+=1
            except Exception as e: print(f"EMU-WONT sub4 {name} {mode} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
