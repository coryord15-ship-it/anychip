#!/usr/bin/env python3
"""Lane W: 9070 XT integer + unsigned deep attempts at 1024/2048, all orientations via addmm-free matmul, plus int_mm at 2048. Attempt everything: WONT text is the result. Full-grid run, stock defaults."""
import time, torch
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"; cells=0
for dn,dt in [("int64",torch.int64),("int32",torch.int32),("int16",torch.int16),("int8",torch.int8),("uint8",torch.uint8)]:
    for n in (1024,2048):
        try:
            lo=0 if dn=="uint8" else -8
            a=torch.randint(lo,8,(n,n),device=dev,dtype=dt); b=torch.randint(lo,8,(n,n),device=dev,dtype=dt)
            c=a@b; torch.cuda.synchronize()
            t0=time.perf_counter()
            for _ in range(5): c=a@b
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
            print(f"RUNS 9070xt intdeep {dn} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s out={c.dtype}",flush=True); cells+=1
        except Exception as e: print(f"WONT 9070xt intdeep {dn} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
try:
    n=2048; a=torch.randint(-8,8,(n,n),device=dev,dtype=torch.int8); b=torch.randint(-8,8,(n,n),device=dev,dtype=torch.int8)
    c=torch._int_mm(a,b.t().contiguous().t() if False else b); torch.cuda.synchronize()
    t0=time.perf_counter()
    for _ in range(5): c=torch._int_mm(a,b)
    torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
    print(f"RUNS 9070xt int8-_int_mm {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s out={c.dtype}",flush=True); cells+=1
except Exception as e: print(f"WONT 9070xt int8-_int_mm 2048^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
