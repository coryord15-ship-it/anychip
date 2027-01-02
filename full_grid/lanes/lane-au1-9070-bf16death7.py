#!/usr/bin/env python3
"""Lane AU1: 9070 XT BF16 death ladder r7 TRULY CLEAN: AT0's NN 45568 attempt started with only 7.44 GiB free because AT0's finally block deleted a,b but not the aa/bb contiguous copies (12.13 GiB still allocated) - tainted. This lane: NN 45568 FIRST in a fresh process with free-memory printed before, then NT 47104 using transpose VIEWS (no .contiguous() copies) so the attempt is not inflated by duplicate tensors; every tensor deleted in finally. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
# NN 45568 clean bisect (interval: 45056 runs / 46080 OOM)
n=45568
free,total=torch.cuda.mem_get_info(dev)
print(f"INFO bf16 death7 NN {n}: freeGiB={free/2**30:.2f} totalGiB={total/2**30:.2f}", flush=True)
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
# NT 47104 view-based (no contiguous copies): operands are a and b.t() views only
n=47104
free,total=torch.cuda.mem_get_info(dev)
print(f"INFO bf16 death7 NT-view {n}: freeGiB={free/2**30:.2f} totalGiB={total/2**30:.2f}", flush=True)
a=None; b=None; c=None
try:
    a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
    bb=b.t()
    _=a@bb; torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(3): c=a@bb
    torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
    print(f"RUNS 9070xt bf16 NT-view {n}^3 death-clean: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
except Exception as e:
    print(f"WONT 9070xt bf16 NT-view {n}^3 DEATHSIZE-clean: {type(e).__name__}: {str(e)[:200]}", flush=True)
finally:
    del a,b,c
    try: torch.cuda.empty_cache()
    except Exception: pass
print(f"CELLS {cells}")
