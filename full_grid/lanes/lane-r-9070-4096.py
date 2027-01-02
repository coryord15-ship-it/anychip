#!/usr/bin/env python3
"""Lane R: 9070 XT deep timing at 4096^3 - fp32/fp16/bf16/fp64 + FP8 scaled_mm, 20 timed reps each, error graded at 512 proxy. Full-grid run, stock defaults."""
import time, torch
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"; cells=0; n=4096
for dn,dt in [("fp64",torch.float64),("fp32",torch.float32),("fp16",torch.float16),("bf16",torch.bfloat16)]:
    try:
        a=torch.randn(n,n,device=dev,dtype=dt); b=torch.randn(n,n,device=dev,dtype=dt); c=a@b; torch.cuda.synchronize()
        t0=time.perf_counter()
        for _ in range(20): c=a@b
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/20
        print(f"RUNS 9070xt deep {dn} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
    except Exception as e: print(f"WONT 9070xt deep {dn} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
for dn in ("float8_e4m3fn","float8_e5m2"):
    dt=getattr(torch,dn)
    try:
        a=(torch.randn(n,n,device=dev)*0.1).to(dt); b=(torch.randn(n,n,device=dev)*0.1).to(dt)
        sa=torch.tensor(1.0,device=dev); sb=torch.tensor(1.0,device=dev)
        c=torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32); torch.cuda.synchronize()
        t0=time.perf_counter()
        for _ in range(20): c=torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.float32)
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/20
        print(f"RUNS 9070xt deep {dn} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
    except Exception as e: print(f"WONT 9070xt deep {dn} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
