#!/usr/bin/env python3
"""Lane AJ3: 9070 XT odd-split massive: E1M6/E2M5/E3M4 mantissa splits timed 8192 (fp32 carrier), graded 4096. Full-grid run."""
import time, torch
cells=0
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
def trunc_mant(x, mbits):
    xi=x.view(torch.int32); mask=(-1 << (23-mbits)) & 0xFFFFFFFF
    return (xi & mask).view(torch.float32)
for name, mbits in (("E1M6-style",6),("E2M5-style",5),("E3M4-style",4)):
    try:
        n=4096; a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
        ref=a.double()@b.double(); c=trunc_mant(a,mbits)@trunc_mant(b,mbits); torch.cuda.synchronize()
        err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        n=8192; a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
        t0=time.perf_counter()
        for _ in range(3): c=trunc_mant(a,mbits)@trunc_mant(b,mbits)
        torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
        print(f"RUNS 9070xt oddsplit {name} 8192^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s grade4096 mean-rel-err={err:.6f}", flush=True); cells+=1
        del a,b,ref,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt oddsplit {name}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
