#!/usr/bin/env python3
"""Lane AR1: 9070 XT BF16 (focus) death ladder round 4 - bisect the death size: 40960 NN runs (AP1/AQ0), 49152 NN+NT OOM (AQ1, a+b+c = 13.53 GiB allocated). Attempts at 43008, 45056, 47104 NN with empty_cache + free-memory print before each, so the exact death rung is recorded. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n in (43008,45056,47104):
    free,total=torch.cuda.mem_get_info(dev)
    print(f"INFO bf16 death4 {n}: freeGiB={free/2**30:.2f} totalGiB={total/2**30:.2f}", flush=True)
    try:
        a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
        _=a@b; torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(3): c=a@b
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
        print(f"RUNS 9070xt bf16 NN {n}^3 death-bisect: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
        del a,b,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 NN {n}^3 DEATHSIZE: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
