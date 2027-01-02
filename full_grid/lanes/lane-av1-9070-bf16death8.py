#!/usr/bin/env python3
"""Lane AV1: 9070 XT BF16 death ladder r8 final bisect: AU1 proved NN 45568 RUNS clean at 112.728 TFLOP/s and AS1/AR1 proved 46080 OOM, so the NN death interval is 45568-46080. This lane attempts NN 45824 fresh (full deletes, free-mem printed) to close the interval to one rung. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
n=45824
free,total=torch.cuda.mem_get_info(dev)
print(f"INFO bf16 death8 NN {n}: freeGiB={free/2**30:.2f} totalGiB={total/2**30:.2f}", flush=True)
a=None; b=None; c=None
try:
    a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
    _=a@b; torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(3): c=a@b
    torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
    print(f"RUNS 9070xt bf16 NN {n}^3 death-clean: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
except Exception as e:
    print(f"WONT 9070xt bf16 NN {n}^3 DEATHSIZE-clean: {type(e).__name__}: {str(e)[:200]}", flush=True)
finally:
    del a,b,c
    try: torch.cuda.empty_cache()
    except Exception: pass
print(f"CELLS {cells}")
