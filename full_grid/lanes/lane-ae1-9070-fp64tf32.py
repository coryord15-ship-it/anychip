#!/usr/bin/env python3
"""Lane AE1: 9070 XT fp64 orientations at 8192 (timed, 3 reps) + TF32 deep:
fp32 GEMM with allow_tf32 on/off at 4096/8192 timed + error grade vs fp64.
Extends lane Y/AD3 orientations to fp64 and settles the TF32 silent-no-op
question at depth on gfx1201. WONT text is the result. Full-grid run."""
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
for mode in ("NN","NT","TN","TT"):
    try:
        n=8192
        a0=torch.randn(n,n,device=dev,dtype=torch.float64)*0.5; b0=torch.randn(n,n,device=dev,dtype=torch.float64)*0.5
        a,b=orient(a0,b0,mode)
        c=a@b; torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(3): c=a@b
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
        print(f"RUNS 9070xt fp64orient {mode} {n}^3: {2.0*n**3/secs/1e12:.4f} TFLOP/s",flush=True); cells+=1
        del a0,b0,a,b,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt fp64orient {mode} 8192^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
for n in (4096,8192):
    for tf32 in (False,True):
        try:
            torch.backends.cuda.matmul.allow_tf32=tf32; torch.backends.cudnn.allow_tf32=tf32
            a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
            c=a@b.t(); torch.cuda.synchronize(); t0=time.perf_counter()
            for _ in range(5): c=a@b.t()
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
            ref=a.double()@b.double().t(); err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
            print(f"RUNS 9070xt tf32={tf32} {n}^3 NT: {2.0*n**3/secs/1e12:.3f} TFLOP/s mean-rel-err={err:.6f}",flush=True); cells+=1
            del a,b,c,ref; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt tf32={tf32} {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
print(f"CELLS {cells}")
