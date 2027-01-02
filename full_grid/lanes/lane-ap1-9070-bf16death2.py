#!/usr/bin/env python3
"""Lane AP1: 9070 XT BF16 (focus) death ladder round 2: NT/TN at 24576, NN/NT at 32768, NN attempt at 40960 (a,b,c ~3.35 GB each at 40960). Death size = first OOM/WONT recorded. 1 warmup + 3 reps timed. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n,mode in ((24576,"NT"),(24576,"TN"),(32768,"NN"),(32768,"NT"),(40960,"NN")):
    try:
        a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
        aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
        _=aa@bb; torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(3): c=aa@bb
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
        print(f"RUNS 9070xt bf16 {mode} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
        del a,b,aa,bb,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 {mode} {n}^3 DEATHSIZE-CANDIDATE: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
