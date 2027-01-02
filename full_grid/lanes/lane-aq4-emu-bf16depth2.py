#!/usr/bin/env python3
"""Lane AQ4: BF16 (focus) emulation track depth round 2: long-K grade 4096x65536x4096, odd-size grade 4097, batched grade 64x1024 slice0 - truncation emulation vs fp64 (5700/iGPU/CPU track; native WONTs on record). Full-grid run."""
import torch
cells=0
def emu(x): return x.bfloat16().float()
try:
    m,k,n=4096,65536,4096; g=torch.Generator().manual_seed(339)
    a=torch.randn(m,k,generator=g)*0.1; b=torch.randn(k,n,generator=g)*0.1
    ref=a.double()@b.double(); c=emu(a)@emu(b)
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 longK grade {m}x{k}x{n}: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 longK grade 4096x65536: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=4097; g=torch.Generator().manual_seed(341)
    a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
    ref=a.double()@b.double(); c=emu(a)@emu(b)
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 grade {n}^3 odd-size: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 grade 4097: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    g=torch.Generator().manual_seed(343)
    a=torch.randn(64,1024,1024,generator=g)*0.5; b=torch.randn(64,1024,1024,generator=g)*0.5
    ref=a[0].double()@b[0].double(); c=(emu(a)@emu(b))[0]
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 bmm grade slice0 64x1024^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 bmm grade 64x1024: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
