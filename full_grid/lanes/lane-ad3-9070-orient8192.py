#!/usr/bin/env python3
"""Lane AD3: 9070 XT plain-float orientations at 8192 - fp16/bf16/fp32 x NN/NT/TN/TT timed (5 reps). Extends lane Y (4096 orientations) to the 8192 rung. WONT text is the result. Full-grid run, stock defaults."""
import time, torch
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"; cells=0
def orient(a,b,mode):
    if mode=="NN": return a,b
    if mode=="NT": return a,b.t()
    if mode=="TN": return a.t(),b
    return a.t(),b.t()
for dn,dt in (("fp16",torch.float16),("bf16",torch.bfloat16),("fp32",torch.float32)):
    for mode in ("NN","NT","TN","TT"):
        try:
            n=8192
            a0=torch.randn(n,n,device=dev,dtype=dt)*0.5; b0=torch.randn(n,n,device=dev,dtype=dt)*0.5
            a,b=orient(a0,b0,mode)
            c=a@b; torch.cuda.synchronize(); t0=time.perf_counter()
            for _ in range(5): c=a@b
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
            print(f"RUNS 9070xt orient8192 {dn} {mode} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
            del a0,b0,a,b,c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt orient8192 {dn} {mode} 8192^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
print(f"CELLS {cells}")
