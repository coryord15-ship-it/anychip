#!/usr/bin/env python3
"""Lane AO1: 9070 XT BF16 (focus) 16384 orientation re-check: NN/NT/TN/TT 3 reps each (AM1 showed ~15 TFLOP/s at 16384 vs ~119 at 8192 on 1 rep), plus NT at 12288 and 20480. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n,modes,reps in ((16384,("NN","NT","TN","TT"),3),(12288,("NT",),1),(20480,("NT",),1)):
    for mode in modes:
        try:
            a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
            aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
            _=aa@bb; torch.cuda.synchronize(); t0=time.perf_counter()
            for _ in range(reps): c=aa@bb
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/reps
            print(f"RUNS 9070xt bf16 {mode} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, {reps} reps)", flush=True); cells+=1
            del a,b,aa,bb,c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt bf16 {mode} {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
print(f"CELLS {cells}")
