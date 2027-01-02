#!/usr/bin/env python3
"""Lane AE5: 9070 XT EXACT error grade at 4096 vs fp64 reference for
fp16/bf16/fp32/fp64 (lane R used a proxy grade), plus denormal/FTZ probe:
fp32 GEMM on denormal-range inputs, output denormals counted. Full-grid run."""
import time, torch
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"; cells=0
for dn,dt in (("fp16",torch.float16),("bf16",torch.bfloat16),("fp32",torch.float32),("fp64",torch.float64)):
    try:
        n=4096; g=torch.Generator().manual_seed(23)
        a=(torch.randn(n,n,generator=g)*0.5); b=(torch.randn(n,n,generator=g)*0.5)
        ref=a.double()@b.double()
        ag=a.to(dtype=dt,device=dev); bg=b.to(dtype=dt,device=dev)
        c=(ag@bg).double().cpu()
        err=((c-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item(); mx=(c-ref).abs().max().item()
        print(f"RUNS 9070xt errgrade4096 {dn}: mean-rel-err={err:.6f} max-abs-err={mx:.5f}",flush=True); cells+=1
        del a,b,ref,ag,bg,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt errgrade4096 {dn}: {type(e).__name__}: {str(e)[:200]}",flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
try:
    n=1024
    a=(torch.rand(n,n,device=dev)*1e-42).float(); b=torch.rand(n,n,device=dev).float()
    c=a@b; torch.cuda.synchronize()
    den=int(((c!=0)&(c.abs()<1.17549435e-38)).sum().item())
    print(f"RUNS 9070xt denormal fp32 {n}^3: denormal-outputs={den} of {n*n} nonzero={int((c!=0).sum().item())}",flush=True); cells+=1
    del a,b,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt denormal fp32: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
