#!/usr/bin/env python3
"""Lane S: CPU anchor at 4096^3 (fp64/fp32, NN+NT) + 2048 int attempts. Slow by design - the CPU anchor for the 4096 census. Full-grid run."""
import time, torch
cells=0
for dn,dt in [("fp64",torch.float64),("fp32",torch.float32)]:
    for orient in ("NN","NT"):
        n=4096
        try:
            a=torch.randn(n,n,dtype=dt); b=torch.randn(n,n,dtype=dt)
            bb=b.t() if orient=="NT" else b; c=a@bb
            t0=time.perf_counter()
            for _ in range(3): c=a@bb
            secs=(time.perf_counter()-t0)/3
            print(f"RUNS cpu deep {dn} {orient} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
        except Exception as e: print(f"WONT cpu deep {dn} {orient} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
