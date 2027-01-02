#!/usr/bin/env python3
"""Lane AS1: 9070 XT BF16 death ladder r5 - AR1: 45056 NN RUNS (135.379), 47104 NN WONT OOM. Bisect with 46080 NN; also attempt 47104 NT (orientation may change the death rung). Free memory printed before each. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n,mode in ((46080,"NN"),(47104,"NT")):
    free,total=torch.cuda.mem_get_info(dev)
    print(f"INFO bf16 death5 {mode} {n}: freeGiB={free/2**30:.2f} totalGiB={total/2**30:.2f}", flush=True)
    try:
        a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
        aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
        _=aa@bb; torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(3): c=aa@bb
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
        print(f"RUNS 9070xt bf16 {mode} {n}^3 death-bisect: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
        del a,b,aa,bb,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 {mode} {n}^3 DEATHSIZE: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
