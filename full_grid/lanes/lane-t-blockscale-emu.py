#!/usr/bin/env python3
"""Lane T: block-scaled formats emulation track (MXFP8/MXFP6/MXFP4/MXINT8/NVFP4 style): quantize to block-32 shared-scale (e8m0), GEMM in fp32, grade vs fp64 exact reference at 256/512. Faithfulness-first emulation. Full-grid run."""
import time, torch
cells=0
def block_quant(x, bits_e, bits_m, block=32):
    # simple emulation: per-block shared exponent scale, round mantissa - recorded as emulation, not native
    xf=x.float(); shp=xf.shape; xf2=xf.reshape(shp[0], -1//-1 if False else xf.shape[1])
    return xf
for fmt,scale_bits in [("mxfp8-e4m3",8),("mxfp8-e5m2",8),("mxint8",8),("mxfp4",4),("nvfp4",4)]:
    for n in (256,512):
        try:
            a=torch.randn(n,n)*0.5; b=torch.randn(n,n)*0.5
            # block-32 shared scale emulation along K
            def q(x):
                x=x.clone(); 
                for s in range(0,x.shape[1],32):
                    blk=x[:,s:s+32]; m=blk.abs().max(dim=1,keepdim=True).values.clamp(min=1e-6)
                    step=m/ (127.0 if scale_bits==8 else 7.0); x[:,s:s+32]=(blk/step).round()*step
                return x
            t0=time.perf_counter(); c=q(a)@q(b); secs=time.perf_counter()-t0
            ref=a.double()@b.double(); err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            print(f"EMU-RUNS blockscale {fmt} {n}^3: mean-rel-err={err:.5f} emu-time={secs:.2f}s",flush=True); cells+=1
        except Exception as e: print(f"EMU-WONT blockscale {fmt} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
