#!/usr/bin/env python3
"""Lane AT0: 9070 XT BF16 death ladder r6 CLEAN attempts: AS1's NT 47104 attempt ran with 11.90 GiB still allocated from the preceding NN 46080 WONT (tensors not freed on the exception path), so it is not a clean rung. This lane attempts ONLY 47104 NT first in a fresh process, then 45568 NN (bisecting the NN death interval 45056 runs / 46080 OOM). Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n,mode in ((47104,"NT"),(45568,"NN")):
    free,total=torch.cuda.mem_get_info(dev)
    print(f"INFO bf16 death6 {mode} {n}: freeGiB={free/2**30:.2f} totalGiB={total/2**30:.2f}", flush=True)
    a=None; b=None
    try:
        a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
        aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
        _=aa@bb; torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(3): c=aa@bb
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
        print(f"RUNS 9070xt bf16 {mode} {n}^3 death-clean: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
    except Exception as e:
        print(f"WONT 9070xt bf16 {mode} {n}^3 DEATHSIZE-clean: {type(e).__name__}: {str(e)[:200]}", flush=True)
    finally:
        try:
            del a,b
        except Exception: pass
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
