#!/usr/bin/env python3
"""Lane AT1: 9070 XT BF16 24576 bistability map: AS2 showed NT 24576 switching between ~107 and ~134 TFLOP/s states between reps (TN mostly 134 with dips to 108-125). This lane records PER-REP rates for NT at neighbor sizes 20480 and 26624 (10 blocked reps each) to map where the two-state behavior starts and stops. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n in (20480,26624):
    try:
        a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
        aa=a; bb=b.t().contiguous()
        _=aa@bb; torch.cuda.synchronize()
        for rep in range(10):
            t0=time.perf_counter(); c=aa@bb; torch.cuda.synchronize(); s=time.perf_counter()-t0
            print(f"RUNS 9070xt bf16 NT {n}^3 blocked rep{rep}: {2.0*n**3/s/1e12:.3f} TFLOP/s", flush=True)
        cells+=1; del a,b,aa,bb,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 NT {n} bistable: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
