#!/usr/bin/env python3
"""Lane Z2: CPU (9900X3D) massive ladder - fp32/fp64 at 8192 NN+NT, fp16/bf16 at 4096/8192 NN. System RAM is the ceiling; the CPU anchor takes real time by design. Full-grid run."""
import time, torch
cells=0
print(f"threads={torch.get_num_threads()}",flush=True)
for dn,dt,sizes,orients in [("fp32",torch.float32,(8192,),("NN","NT")),("fp64",torch.float64,(8192,),("NN","NT")),("fp16",torch.float16,(4096,8192),("NN",)),("bf16",torch.bfloat16,(4096,8192),("NN",))]:
    for n in sizes:
        for orient in orients:
            try:
                a=torch.randn(n,n,dtype=dt); b=torch.randn(n,n,dtype=dt)
                bb=b.t() if orient=="NT" else b; c=a@bb
                reps=2 if n<=4096 else 1
                t0=time.perf_counter()
                for _ in range(reps): c=a@bb
                secs=(time.perf_counter()-t0)/reps
                print(f"RUNS cpu massive {dn} {orient} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
                del a,b,bb,c
            except Exception as e: print(f"WONT cpu massive {dn} {orient} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
