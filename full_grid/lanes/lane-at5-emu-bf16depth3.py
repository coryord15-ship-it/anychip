#!/usr/bin/env python3
"""Lane AT5: BF16 emulation-track depth r3: bmm 128x1024 grade, tall 8192x1024x2048 and wide 2048x1024x8192 grades, and K-split accumulation-order grade (single-pass vs 4 K-blocks summed) at 2048x32768x2048. Full-grid run."""
import torch
cells=0
def emu(x): return x.bfloat16().float()
try:
    g=torch.Generator().manual_seed(421)
    a=torch.randn(128,1024,1024,generator=g)*0.5; b=torch.randn(128,1024,1024,generator=g)*0.5
    ref=a[0].double()@b[0].double(); c=torch.bmm(emu(a),emu(b))
    err=((c[0].double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 bmm grade 128x1024 slice0: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 bmm128 grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
for (m,k,n,seed) in ((8192,1024,2048,423),(2048,1024,8192,425)):
    try:
        g=torch.Generator().manual_seed(seed)
        a=torch.randn(m,k,generator=g)*0.5; b=torch.randn(k,n,generator=g)*0.5
        ref=a.double()@b.double(); c=emu(a)@emu(b)
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS emu-bf16 rect grade {m}x{k}x{n}: mean-rel-err={err:.6f}", flush=True); cells+=1
        del a,b,ref,c
    except Exception as e:
        print(f"EMU-WONT emu-bf16 rect grade {m}x{k}x{n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    m,k,n=2048,32768,2048; kb=k//4; g=torch.Generator().manual_seed(427)
    a=torch.randn(m,k,generator=g)*0.1; b=torch.randn(k,n,generator=g)*0.1
    ref=a.double()@b.double(); c1=emu(a)@emu(b); c2=torch.zeros(m,n)
    for j in range(4): c2+=(emu(a[:,j*kb:(j+1)*kb])@emu(b[j*kb:(j+1)*kb]))
    e1=((c1.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    e2=((c2.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 Ksplit grade {m}x{k}x{n}: singlepass={e1:.6f} ksplit4={e2:.6f}", flush=True); cells+=1
    del a,b,ref,c1,c2
except Exception as e:
    print(f"EMU-WONT emu-bf16 Ksplit grade: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
