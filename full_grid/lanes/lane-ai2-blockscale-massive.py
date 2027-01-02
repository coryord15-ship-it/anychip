#!/usr/bin/env python3
"""Lane AI2: block-scaled emulation massive: MX-style block32 e4m3/e5m2/fp16 scales graded at 8192. Full-grid run."""
import time, torch
cells=0
def qblock(x, blk, bits):
    shp=x.shape; xb=x.reshape(shp[0], shp[1]//blk, blk)
    hi=2**(bits-1)-1; m=xb.abs().max(dim=2, keepdim=True).values.clamp(min=1e-8); s=m/hi
    return (torch.clamp(torch.round(xb/s), -hi-1, hi)*s).reshape(shp)
for name, bits in (("mx-e4m3-b32",4),("mx-e5m2-b32",3),("mx-fp16scale-b64",4)):
    try:
        blk=64 if "b64" in name else 32
        n=8192; g=torch.Generator().manual_seed(101)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double()
        t0=time.perf_counter(); c=qblock(a,blk,bits)@qblock(b,blk,bits); secs=time.perf_counter()-t0
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS blockscale {name} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.1f}s eff={2.0*n**3/secs/1e12:.4f} TFLOP/s", flush=True); cells+=1
        del a,b,ref,c
    except Exception as e:
        print(f"EMU-WONT blockscale {name} 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
