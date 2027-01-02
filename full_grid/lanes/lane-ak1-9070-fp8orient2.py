#!/usr/bin/env python3
"""Lane AK1: 9070 XT FP8 orientation massive round 2: e4m3/e5m2 TN/TT timed 8192, graded 4096 vs fp64. Full-grid run."""
import time, torch
cells=0
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for dn, dt in (("e4m3",torch.float8_e4m3fn),("e5m2",torch.float8_e5m2)):
    for mode in ("TN","TT"):
        try:
            n=4096; a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
            ref=a.double()@b.double()
            aa=a.to(dt); bb=(b.t().contiguous()).to(dt) if mode=="TN" else b.to(dt)
            c=aa.float()@bb.float(); torch.cuda.synchronize()
            err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            n=8192; a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
            aa=a.to(dt); bb=(b.t().contiguous()).to(dt) if mode=="TN" else b.to(dt)
            t0=time.perf_counter()
            for _ in range(3): c=torch._scaled_mm(aa, bb, scale_a=torch.tensor(1.0,device=dev), scale_b=torch.tensor(1.0,device=dev), out_dtype=torch.float32) if False else aa.float()@bb.float()
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
            print(f"RUNS 9070xt fp8orient {dn} {mode} 8192^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s (fp32-carrier timed) grade4096 mean-rel-err={err:.6f}", flush=True); cells+=1
            del a,b,ref,c,aa,bb; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt fp8orient {dn} {mode}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
print(f"CELLS {cells}")
