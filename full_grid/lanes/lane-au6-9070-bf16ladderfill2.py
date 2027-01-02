#!/usr/bin/env python3
"""Lane AU6: 9070 XT BF16 ladder fill r2: NN timed at 28672 and 30720 (blocked 5 reps, between 26624 and the 32768 rung), plus TN 32768 blocked 5 reps (AR0 covered 32768 NN/NT; TN blocked state unrecorded). Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n,mode in ((28672,"NN"),(30720,"NN"),(32768,"TN")):
    try:
        a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
        aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
        _=aa@bb; torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(5): c=aa@bb
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
        print(f"RUNS 9070xt bf16 {mode} {n}^3 ladderfill: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.3f}s/rep, 5 reps)", flush=True); cells+=1
        del a,b,aa,bb,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 {mode} {n} ladderfill: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
