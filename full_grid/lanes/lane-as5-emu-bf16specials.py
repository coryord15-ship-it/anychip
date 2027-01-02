#!/usr/bin/env python3
"""Lane AS5: BF16 emulation-track specials: NaN propagation (count NaNs in output vs reference - native record says CPU emulation can erase NaN, so this grades the emu track itself), Inf handling, zero inputs, and scale axis grades at 1e2 and 1e-2 with RMS-normalized error alongside clamped rel-err. Full-grid run."""
import torch
cells=0
def emu(x): return x.bfloat16().float()
try:
    n=1024; g=torch.Generator().manual_seed(409)
    a=torch.randn(n,n,generator=g); b=torch.randn(n,n,generator=g)
    a[0,0]=float("nan"); a[5,100]=float("nan")
    ref=a.double()@b.double(); c=emu(a)@emu(b)
    print(f"EMU-RUNS emu-bf16 NaN grade {n}^3: refNaN={torch.isnan(ref).sum().item()} emuNaN={torch.isnan(c).sum().item()}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 NaN grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=1024; g=torch.Generator().manual_seed(411)
    a=torch.randn(n,n,generator=g); b=torch.randn(n,n,generator=g); a[0,0]=float("inf")
    ref=a.double()@b.double(); c=emu(a)@emu(b)
    print(f"EMU-RUNS emu-bf16 Inf grade {n}^3: refInf={torch.isinf(ref).sum().item()} emuInf={torch.isinf(c).sum().item()} refNaN={torch.isnan(ref).sum().item()} emuNaN={torch.isnan(c).sum().item()}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 Inf grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=2048; a=torch.zeros(n,n); b=torch.randn(n,n)
    c=emu(a)@emu(b)
    print(f"EMU-RUNS emu-bf16 zero grade {n}^3: outAbsMax={c.abs().max().item():.6f}", flush=True); cells+=1
    del a,b,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 zero grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
for scale,seed in ((1e2,413),(1e-2,415)):
    try:
        n=4096; g=torch.Generator().manual_seed(seed)
        a=torch.randn(n,n,generator=g)*scale; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double(); c=emu(a)@emu(b)
        rel=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        rms=(((c.double()-ref)**2).mean().sqrt()/(ref**2).mean().sqrt()).item()
        print(f"EMU-RUNS emu-bf16 scale{scale} grade {n}^3: rel={rel:.6f} rms={rms:.6f}", flush=True); cells+=1
        del a,b,ref,c
    except Exception as e:
        print(f"EMU-WONT emu-bf16 scale{scale} grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
