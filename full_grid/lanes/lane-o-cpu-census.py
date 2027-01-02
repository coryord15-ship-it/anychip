#!/usr/bin/env python3
"""Lane O: CPU (9900X3D) extended census - anchor processor.
Formats x sizes x orientations on CPU torch, graded vs fp64 at 512.
Full-grid run, Jan 2 2027."""
import time, torch
print(f"threads={torch.get_num_threads()}",flush=True)
cells=0
fmts=[("fp64",torch.float64),("fp32",torch.float32),("fp16",torch.float16),("bf16",torch.bfloat16)]
for dn,dt in fmts:
    for n in (512,1024,2048):
        for orient in ("NN","NT","TN","TT"):
            try:
                a=torch.randn(n,n,dtype=dt); b=torch.randn(n,n,dtype=dt)
                aa=a.t() if orient[0]=="T" else a; bb=b.t() if orient[1]=="T" else b
                c=aa@bb; reps=5 if n<=1024 else 3
                t0=time.perf_counter()
                for _ in range(reps): c=aa@bb
                secs=(time.perf_counter()-t0)/reps; tf=2.0*n**3/secs/1e12
                extra=""
                if n==512:
                    ref=(a.double().t() if orient[0]=="T" else a.double())@(b.double().t() if orient[1]=="T" else b.double())
                    extra=f" maxerr={(c.double()-ref).abs().max().item():.5f}"
                print(f"RUNS cpu {dn} {orient} {n}^3: {tf:.3f} TFLOP/s{extra}",flush=True); cells+=1
            except Exception as e:
                print(f"WONT cpu {dn} {orient} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
# int CPU attempts
for dn,dt in [("int64",torch.int64),("int32",torch.int32),("int16",torch.int16),("int8",torch.int8)]:
    n=512
    try:
        a=torch.randint(-8,8,(n,n),dtype=dt); b=torch.randint(-8,8,(n,n),dtype=dt); c=a@b
        print(f"RUNS cpu {dn} {n}^3: out={c.dtype}",flush=True); cells+=1
    except Exception as e:
        print(f"WONT cpu {dn} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
