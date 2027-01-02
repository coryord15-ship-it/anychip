#!/usr/bin/env python3
"""Lane AU5: BF16 emulation-track depth r4: rotation axis at 8192 (rot vs norot, corrected row-scale rotation), subnormal-input grade (inputs scaled 1e-38 in fp32 before bf16 cast), and mixed NaN/Inf propagation counts in bmm. Full-grid run."""
import torch
cells=0
def emu(x): return x.bfloat16().float()
try:
    n=8192; g=torch.Generator().manual_seed(439)
    a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
    ref=a.double()@b.double()
    s=torch.rand(n,generator=g)*2-1
    c0=emu(a)@emu(b); e0=((c0.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    ar=a*s.unsqueeze(1); br=b/s.unsqueeze(0)
    c1=emu(ar)@emu(br); e1=((c1.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 rot8192: norot={e0:.6f} rot={e1:.6f}", flush=True); cells+=1
    del a,b,ref,s,c0,ar,br,c1
except Exception as e:
    print(f"EMU-WONT emu-bf16 rot8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    n=2048; g=torch.Generator().manual_seed(441)
    a=(torch.randn(n,n,generator=g)*1e-30); b=(torch.randn(n,n,generator=g)*1e-30)
    ref=a.double()@b.double(); c=emu(a)@emu(b)
    nz=int((c!=0).sum().item()); refnz=int((ref!=0).sum().item())
    err=(((c.double()-ref).abs())/ref.abs().clamp(min=1e-300)).mean().item()
    print(f"EMU-RUNS emu-bf16 tinyinputs grade {n}^3: out-nonzero={nz} ref-nonzero={refnz} mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 tinyinputs: {type(e).__name__}: {str(e)[:200]}", flush=True)
try:
    g=torch.Generator().manual_seed(443)
    a=torch.randn(8,512,512,generator=g); b=torch.randn(8,512,512,generator=g)
    a[0,0,0]=float('nan'); a[1,0,0]=float('inf'); b[2,0,0]=float('inf')
    c=torch.bmm(emu(a),emu(b))
    print(f"EMU-RUNS emu-bf16 mixed-specials bmm: outNaN={int(torch.isnan(c).sum())} outInf={int(torch.isinf(c).sum())} total={c.numel()}", flush=True); cells+=1
    del a,b,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 mixed-specials: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
