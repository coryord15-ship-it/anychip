#!/usr/bin/env python3
"""Lane AR5: BF16 (focus) emulation track: rotation axis (rot vs norot grade at 4096, Hadamard-style sign-flip rotation applied pre-cast) + specials round 2 (zero/denormal-scale inputs graded). 5700/iGPU/CPU track; native WONTs on record. Full-grid run."""
import torch
cells=0
def emu(x): return x.bfloat16().float()
try:
    n=4096; g=torch.Generator().manual_seed(353)
    a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
    ref=a.double()@b.double(); c=emu(a)@emu(b)
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 norot grade {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 norot grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=4096; g=torch.Generator().manual_seed(353)
    a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
    s=torch.where(torch.rand(n,generator=g)>0.5,1.0,-1.0)
    ar=a*s; br=b/s.unsqueeze(0)
    ref=a.double()@b.double(); c=emu(ar)@emu(br)
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 rot(signflip) grade {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,s,ar,br,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 rot grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=2048; g=torch.Generator().manual_seed(355)
    a=torch.randn(n,n,generator=g)*1e-30; b=torch.randn(n,n,generator=g)*0.5
    ref=a.double()@b.double(); c=emu(a)@emu(b)
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 tiny-scale grade {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 tiny-scale grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
