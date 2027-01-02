#!/usr/bin/env python3
"""Lane AB2: odd-split floats deep on the 9070 XT GPU emulation track - quantize to the format grid on GPU, GEMM in fp32 on GPU at 2048/4096 timed (5 reps), error graded vs fp64 at 1024. Extends lane V (CPU emulation) to depth on the 9070 per the per-processor depth rule. Full-grid run, stock defaults."""
import time, torch
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"; cells=0
def quantize(x, eb, mb):
    maxexp=(2**eb)-2; bias=(2**(eb-1))-1
    ax=x.abs().clamp(min=1e-30)
    e=torch.floor(torch.log2(ax)).clamp(min=-bias, max=maxexp-bias)
    step=torch.exp2(e-mb)
    q=torch.round(x/step)*step
    return torch.where(x==0, torch.zeros_like(q), q)
for fmt,eb,mb in [("e1m6",1,6),("e2m5",2,5),("e3m4",3,4),("e6m1",6,1),("e2m3-6bit",2,3)]:
    for n in (2048,4096):
        try:
            a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5
            qa=quantize(a,eb,mb); qb=quantize(b,eb,mb)
            c=qa@qb; torch.cuda.synchronize(); t0=time.perf_counter()
            for _ in range(5): c=qa@qb
            torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/5
            print(f"EMU-RUNS 9070xt oddsplit {fmt} {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s (fp32 carrier)",flush=True); cells+=1
            del a,b,qa,qb,c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"EMU-WONT 9070xt oddsplit {fmt} {n}^3: {type(e).__name__}: {str(e)[:200]}",flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
    try:
        n=1024; g=torch.Generator().manual_seed(3)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        ref=a.double()@b.double()
        qa=quantize(a.to(dev),eb,mb).cpu(); qb=quantize(b.to(dev),eb,mb).cpu()
        c=qa@qb; err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
        print(f"EMU-RUNS 9070xt oddsplit {fmt} errgrade {n}^3: mean-rel-err={err:.5f}",flush=True); cells+=1
    except Exception as e: print(f"EMU-WONT 9070xt oddsplit {fmt} errgrade: {type(e).__name__}: {str(e)[:200]}",flush=True)
print(f"CELLS {cells}")
