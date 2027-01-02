#!/usr/bin/env python3
"""Lane AS0: S18 CHECK-UP of AR5 emu bf16 rotation result. AR5 rot(signflip) grade err 12.421753 vs norot 0.028891 - FLAGGED: the AR5 lane divided b by s as a ROW vector (b/s.unsqueeze(0), scaling b's columns) while a was column-scaled, so A'@B' != A@B by construction - suspected harness bug. This lane interleaves: norot control, rot-CORRECTED (b rows scaled: b*s.unsqueeze(1), s=+-1 so inverse=itself), and the AR5 buggy variant reproduced once, same seed/inputs. Plus tiny-scale grade with RMS-normalized error (AR5's clamped rel-err read 0.000000, a degenerate metric). Full-grid run."""
import torch
cells=0
def emu(x): return x.bfloat16().float()
def grade(c,ref):
    rel=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    rms=(((c.double()-ref)**2).mean().sqrt()/ (ref**2).mean().sqrt()).item()
    return rel,rms
for seed in (353,401):
    try:
        n=4096; g=torch.Generator().manual_seed(seed)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        s=torch.where(torch.rand(n,generator=g)>0.5,1.0,-1.0)
        ref=a.double()@b.double()
        cn=emu(a)@emu(b); rel,rms=grade(cn,ref)
        print(f"EMU-RUNS emu-bf16 norot grade seed{seed} {n}^3: rel={rel:.6f} rms={rms:.6f}", flush=True)
        cr=emu(a*s)@emu(b*s.unsqueeze(1)); rel,rms=grade(cr,ref)
        print(f"EMU-RUNS emu-bf16 rotFIXED grade seed{seed} {n}^3: rel={rel:.6f} rms={rms:.6f}", flush=True)
        cells+=1; del a,b,s,ref,cn,cr
    except Exception as e:
        print(f"EMU-WONT emu-bf16 rotfix seed{seed}: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=4096; g=torch.Generator().manual_seed(353)
    a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
    s=torch.where(torch.rand(n,generator=g)>0.5,1.0,-1.0)
    ref=a.double()@b.double(); cb=emu(a*s)@emu(b/s.unsqueeze(0)); rel,rms=grade(cb,ref)
    print(f"EMU-RUNS emu-bf16 rotBUGGY-repro grade {n}^3: rel={rel:.6f} rms={rms:.6f}", flush=True); cells+=1
    del a,b,s,ref,cb
except Exception as e:
    print(f"EMU-WONT emu-bf16 rotbuggy repro: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=2048; g=torch.Generator().manual_seed(355)
    a=torch.randn(n,n,generator=g)*1e-30; b=torch.randn(n,n,generator=g)*0.5
    ref=a.double()@b.double(); c=emu(a)@emu(b); rel,rms=grade(c,ref)
    print(f"EMU-RUNS emu-bf16 tiny-scale grade {n}^3: rel={rel:.6f} rms={rms:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 tiny-scale rms: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
