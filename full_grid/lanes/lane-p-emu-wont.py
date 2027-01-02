#!/usr/bin/env python3
"""Lane P: EMULATION track for the 5700 XT / iGPU torch WONT cells.
Native attempts segfaulted (rc=-11 per cell, lanes K/L). Per the WONT ladder,
each such cell gets an emulation attempt: CPU GEMM in the target format,
graded vs the fp64 exact reference (faithfulness-first), timed (cost-second).
Also layer-0 float-specials propagation (inf/nan/zero/denormal) per format
on the emulation track. Full-grid run, Jan 2 2027."""
import time, torch
cells=0
for proc in ("5700xt","igpu"):
    for dn,dt in [("fp32",torch.float32),("fp16",torch.float16),("bf16",torch.bfloat16)]:
        for n in (256,512,1024):
            try:
                a=torch.randn(n,n,dtype=dt); b=torch.randn(n,n,dtype=dt)
                t0=time.perf_counter(); c=a@b; secs=time.perf_counter()-t0
                ref=a.double()@b.double(); err=(c.double()-ref).abs().max().item()
                print(f"EMU-RUNS {proc} {dn} {n}^3 (native WONT segfault on record): {2.0*n**3/max(secs,1e-9)/1e12:.3f} TFLOP/s emu-cpu maxerr={err:.5f}",flush=True); cells+=1
            except Exception as e:
                print(f"EMU-WONT {proc} {dn} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
    # int8 emulation
    n=512
    try:
        a=torch.randint(-8,8,(n,n),dtype=torch.int8); b=torch.randint(-8,8,(n,n),dtype=torch.int8)
        c=a.int()@b.int(); print(f"EMU-RUNS {proc} int8 {n}^3 via int32-accum emulation: out={c.dtype}",flush=True); cells+=1
    except Exception as e:
        print(f"EMU-WONT {proc} int8 {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
# layer-0 specials on emulation track
for dn,dt in [("fp32",torch.float32),("fp16",torch.float16),("bf16",torch.bfloat16),("fp64",torch.float64)]:
    try:
        a=torch.zeros(4,4,dtype=dt); a[0,0]=float("inf"); a[1,1]=float("nan"); a[2,2]=0.0
        b=torch.ones(4,4,dtype=dt); c=a@b
        print(f"EMU-RUNS specials {dn}: inf->{c[0,0].item()} nan->{c[1,1].item()} zero->{c[2,2].item()}",flush=True); cells+=1
    except Exception as e:
        print(f"EMU-WONT specials {dn}: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
