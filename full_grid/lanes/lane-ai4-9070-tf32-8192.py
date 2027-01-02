#!/usr/bin/env python3
"""Lane AI4: 9070 XT TF32 on/off deep at 8192 with error grade vs fp64. Full-grid run."""
import time, torch
cells=0
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for on in (True, False):
    try:
        torch.backends.cuda.matmul.allow_tf32=on; torch.backends.cudnn.allow_tf32=on
        n=8192; a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
        ref=(a.double()@b.double())
        c=a@b; torch.cuda.synchronize()
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        t0=time.perf_counter()
        for _ in range(3): c=a@b
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
        print(f"RUNS 9070xt tf32={on} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s mean-rel-err={err:.6f} (3 reps)", flush=True); cells+=1
        del a,b,ref,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt tf32={on} 8192: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
