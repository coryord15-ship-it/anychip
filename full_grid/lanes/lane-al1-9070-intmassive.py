#!/usr/bin/env python3
"""Lane AL1: 9070 XT integer massive orientations: _int_mm int8 timed 8192 (3 reps) / 16384 (1 rep), int32 NN/TN attempts at 8192. Full-grid run."""
import time, torch
cells=0
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n, reps in ((8192,3),(16384,1)):
    try:
        a=torch.randint(-8,8,(n,n),device=dev,dtype=torch.int8); b=torch.randint(-8,8,(n,n),device=dev,dtype=torch.int8)
        t0=time.perf_counter()
        for _ in range(reps): c=torch._int_mm(a, b.t().contiguous())
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/reps
        print(f"RUNS 9070xt int8 _int_mm {n}^3: {2.0*n**3/secs/1e12:.3f} TOPS ({secs:.2f}s/rep)", flush=True); cells+=1
        del a,b,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt int8 _int_mm {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
for mode in ("NN","TN"):
    try:
        n=8192; a=torch.randint(-100,100,(n,n),device=dev,dtype=torch.int32); b=torch.randint(-100,100,(n,n),device=dev,dtype=torch.int32)
        bb=b.t().contiguous() if mode=="TN" else b
        t0=time.perf_counter(); c=a@bb; torch.cuda.synchronize(); secs=time.perf_counter()-t0
        print(f"RUNS 9070xt int32 {mode} {n}^3: {2.0*n**3/secs/1e12:.3f} TOPS ({secs:.2f}s)", flush=True); cells+=1
        del a,b,bb,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt int32 {mode} 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
