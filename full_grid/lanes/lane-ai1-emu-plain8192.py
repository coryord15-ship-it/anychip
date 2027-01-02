#!/usr/bin/env python3
"""Lane AI1: 5700 XT/iGPU emulation-track plain floats at 8192 graded vs fp64 (native WONT on record). Full-grid run."""
import time, torch
cells=0
def emu(x, dt):
    if dt==torch.float16: return x.half().float()
    if dt==torch.bfloat16: return x.bfloat16().float()
    return x
for dn, dt in (("fp16",torch.float16),("bf16",torch.bfloat16),("fp32",torch.float32)):
    try:
        n=8192; g=torch.Generator().manual_seed(97)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double()
        t0=time.perf_counter(); c=emu(a,dt)@emu(b,dt); secs=time.perf_counter()-t0
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS emu-plain {dn} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s eff={2.0*n**3/secs/1e12:.4f} TFLOP/s (5700/iGPU track)", flush=True); cells+=1
        del a,b,ref,c
    except Exception as e:
        print(f"EMU-WONT emu-plain {dn} 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
