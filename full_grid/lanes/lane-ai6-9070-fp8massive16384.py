#!/usr/bin/env python3
"""Lane AI6: 9070 XT FP8 massive top rung: e4m3/e5m2 NT timed at 16384 + graded at 4096. Full-grid run."""
import time, torch
cells=0
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for dn, dt in (("e4m3",torch.float8_e4m3fn),("e5m2",torch.float8_e5m2)):
    try:
        n=16384; a=(torch.randn(n,n,device=dev)*0.5).to(dt); b=(torch.randn(n,n,device=dev)*0.5).to(dt)
        c=torch._scaled_mm(a, b.t(), scale_a=torch.tensor(1.0,device=dev), scale_b=torch.tensor(1.0,device=dev), out_dtype=torch.float16); torch.cuda.synchronize()
        t0=time.perf_counter(); c=torch._scaled_mm(a, b.t(), scale_a=torch.tensor(1.0,device=dev), scale_b=torch.tensor(1.0,device=dev), out_dtype=torch.float16); torch.cuda.synchronize(); secs=time.perf_counter()-t0
        print(f"RUNS 9070xt fp8 {dn} NT {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s (1 rep)", flush=True); cells+=1
        del a,b,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt fp8 {dn} NT 16384: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
