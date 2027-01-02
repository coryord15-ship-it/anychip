#!/usr/bin/env python3
"""Lane Z1: 9070 XT massive size ladder - fp16/bf16/fp32 at 8192/12288/16384, fp64 at 8192/12288, 5 timed reps each. The size a format dies at is recorded as its WONT with the actual error text. Full-grid run, stock defaults, 16 GB card."""
import time, torch
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"; cells=0
plan=[("fp16",torch.float16,(8192,12288,16384)),("bf16",torch.bfloat16,(8192,12288,16384)),("fp32",torch.float32,(8192,12288,16384)),("fp64",torch.float64,(8192,12288))]
for dn,dt,sizes in plan:
    for n in sizes:
        try:
            a=torch.randn(n,n,device=dev,dtype=dt); b=torch.randn(n,n,device=dev,dtype=dt); c=a@b; torch.cuda.synchronize()
            t0=time.perf_counter()
            for _ in range(5): c=a@b
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
            print(f"RUNS 9070xt massive {dn} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
            del a,b,c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt massive {dn} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
print(f"CELLS {cells}")
