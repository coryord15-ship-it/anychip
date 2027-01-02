#!/usr/bin/env python3
"""Lane AN5: BF16 (focus format) emulation track for 5700/iGPU/CPU: bf16-truncation emulation graded at 8192 vs fp64, plus rotation-axis attempt (rot vs norot) graded at 4096 per GRID-RULES S15 (attempted even though rotation is a <=4-bit axis). Full-grid run."""
import time, torch
cells=0
def bf16emu(x): return x.bfloat16().float()
def rot(x):
    y=x.clone(); y[::2, ::2]=-y[::2, ::2]; y[1::2, 1::2]=-y[1::2, 1::2]; return y
try:
    n=8192; g=torch.Generator().manual_seed(223)
    a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
    ref=a.double()@b.double()
    t0=time.perf_counter(); c=bf16emu(a)@bf16emu(b); secs=time.perf_counter()-t0
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"EMU-RUNS emu-bf16 {n}^3: mean-rel-err={err:.6f} emu-time={secs:.1f}s (5700/iGPU/CPU track)", flush=True); cells+=1
    del a,b,ref,c
except Exception as e:
    print(f"EMU-WONT emu-bf16 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
for r in (False, True):
    try:
        n=4096; g=torch.Generator().manual_seed(227)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double()
        aa=rot(a) if r else a; bb=rot(b) if r else b
        c=bf16emu(aa)@bf16emu(bb)
        if r: c=rot(c)
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS emu-bf16 rotation rot={r} {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
        del a,b,ref,c,aa,bb
    except Exception as e:
        print(f"EMU-WONT emu-bf16 rotation rot={r} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
