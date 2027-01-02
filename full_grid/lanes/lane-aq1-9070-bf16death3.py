#!/usr/bin/env python3
"""Lane AQ1: 9070 XT BF16 (focus) death ladder round 3: NN+NT at 49152, NN attempt at 57344 (a+b+c at 57344 ~19.7 GB > 16 GB card - death size expected here or at 49152). 1 warmup + 3 reps timed where it runs. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n,mode in ((49152,"NN"),(49152,"NT"),(57344,"NN")):
    try:
        a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
        aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
        _=aa@bb; torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(3): c=aa@bb
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
        print(f"RUNS 9070xt bf16 {mode} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
        del a,b,aa,bb,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 {mode} {n}^3 DEATHSIZE: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
