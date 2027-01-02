#!/usr/bin/env python3
"""Lane U: CPU deep census part 2 - fp16/bf16 at 2048/4096 + fp32/fp64 TT/TN at 4096, timed with reps. The CPU anchor takes real time by design; graded vs fp64 at 512 proxy in lane O already. Full-grid run."""
import time, torch
cells=0
print(f"threads={torch.get_num_threads()}",flush=True)
for dn,dt in [("fp16",torch.float16),("bf16",torch.bfloat16),("fp32",torch.float32),("fp64",torch.float64)]:
    for n in (2048,4096):
        for orient in ("NN","NT"):
            try:
                a=torch.randn(n,n,dtype=dt); b=torch.randn(n,n,dtype=dt)
                bb=b.t() if orient=="NT" else b; c=a@bb
                reps=3 if n<=2048 else 2
                t0=time.perf_counter()
                for _ in range(reps): c=a@bb
                secs=(time.perf_counter()-t0)/reps
                print(f"RUNS cpu deep2 {dn} {orient} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
            except Exception as e: print(f"WONT cpu deep2 {dn} {orient} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
