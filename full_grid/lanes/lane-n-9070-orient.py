#!/usr/bin/env python3
"""Lane N: RX 9070 XT orientation x format census (NN/NT/TN/TT).
Layer-1 census extension: for each float format and size, attempt all four
GEMM orientations, grade error vs fp32 reference at 256, time the rest.
FP8 runs via _scaled_mm (NT native; other orientations attempted and their
WONT text recorded). Full-grid run, stock defaults, Jan 2 2027."""
import time, torch
target=None
for i in range(torch.cuda.device_count()):
    n=torch.cuda.get_device_name(i); print(f"device {i}: {n}",flush=True)
    if "9070" in n: target=i
if target is None:
    print("WONT: 9070 not found"); print("CELLS 0"); raise SystemExit(0)
dev=f"cuda:{target}"; cells=0
fmts=[("fp64",torch.float64),("fp32",torch.float32),("fp16",torch.float16),("bf16",torch.bfloat16)]
def attempt(a,b,orient):
    aa=a.t() if orient[0]=="T" else a; bb=b.t() if orient[1]=="T" else b
    return aa@bb
for dn,dt in fmts:
    for n in (256,1024,2048):
        for orient in ("NN","NT","TN","TT"):
            try:
                a=torch.randn(n,n,device=dev,dtype=dt); b=torch.randn(n,n,device=dev,dtype=dt)
                c=attempt(a,b,orient); torch.cuda.synchronize()
                reps=10 if n<=1024 else 5
                t0=time.perf_counter()
                for _ in range(reps): c=attempt(a,b,orient)
                torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/reps
                tf=2.0*n**3/secs/1e12
                extra=""
                if n==256:
                    ref=(a.float().t() if orient[0]=="T" else a.float())@(b.float().t() if orient[1]=="T" else b.float())
                    extra=f" maxerr={(c.float()-ref).abs().max().item():.4f}"
                print(f"RUNS 9070xt {dn} {orient} {n}^3: {tf:.3f} TFLOP/s{extra}",flush=True); cells+=1
            except Exception as e:
                print(f"WONT 9070xt {dn} {orient} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
for dn in ("float8_e4m3fn","float8_e5m2","float8_e4m3fnuz","float8_e5m2fnuz"):
    dt=getattr(torch,dn,None)
    if dt is None: continue
    for orient in ("NN","NT","TN","TT"):
        n=1024
        try:
            a=(torch.randn(n,n,device=dev)*0.1).to(dt); b=(torch.randn(n,n,device=dev)*0.1).to(dt)
            sa=torch.tensor(1.0,device=dev); sb=torch.tensor(1.0,device=dev)
            bb=b if orient=="NT" else b.t()
            c=torch._scaled_mm(a,bb,scale_a=sa,scale_b=sb,out_dtype=torch.float32); torch.cuda.synchronize()
            t0=time.perf_counter()
            for _ in range(5): c=torch._scaled_mm(a,bb,scale_a=sa,scale_b=sb,out_dtype=torch.float32)
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
            print(f"RUNS 9070xt {dn} {orient} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s",flush=True); cells+=1
        except Exception as e:
            print(f"WONT 9070xt {dn} {orient} {n}^3: {type(e).__name__}: {str(e)[:250]}",flush=True)
print(f"CELLS {cells}")
