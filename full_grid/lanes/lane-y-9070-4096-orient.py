#!/usr/bin/env python3
"""Lane Y: 9070 XT orientation census at 4096^3 - fp64/fp32/fp16/bf16 x NN/NT/TN/TT, 10 reps. Completes the orientation family at the census size. Full-grid run, stock defaults."""
import time, torch
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"; cells=0; n=4096
for dn,dt in [("fp64",torch.float64),("fp32",torch.float32),("fp16",torch.float16),("bf16",torch.bfloat16)]:
    for orient in ("NN","NT","TN","TT"):
        try:
            a=torch.randn(n,n,device=dev,dtype=dt); b=torch.randn(n,n,device=dev,dtype=dt)
            aa=a.t() if orient[0]=="T" else a; bb=b.t() if orient[1]=="T" else b
            c=aa@bb; torch.cuda.synchronize()
            t0=time.perf_counter()
            for _ in range(10): c=aa@bb
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/10
            print(f"RUNS 9070xt deep-orient {dn} {orient} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
        except Exception as e: print(f"WONT 9070xt deep-orient {dn} {orient} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
