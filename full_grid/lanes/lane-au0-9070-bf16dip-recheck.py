#!/usr/bin/env python3
"""Lane AU0: S18 CHECK-UP for AT1's 26624 NT rep7 dip to 38.121 TFLOP/s (single rep, ~3.6x below its ~136.5 neighbors): re-run 26624 NT with 20 blocked reps, interleaved A/B with the 24576 NT bistable control every 5 reps, config recorded (sclk via torch clock_rate, mem, versions). Verdict criteria: dip recurs -> flag stays/CONFIRMED pattern; no dip in 20 reps -> ARTIFACT (transient). Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
print(f"INFO dip-recheck config: torch={torch.__version__} dev={torch.cuda.get_device_name(t)} clockMHz={torch.cuda.clock_rate(t) if hasattr(torch.cuda,'clock_rate') else 'n/a'}", flush=True)
def bench(n,tag,rep):
    a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
    aa=a; bb=b.t().contiguous(); _=aa@bb; torch.cuda.synchronize()
    t0=time.perf_counter(); c=aa@bb; torch.cuda.synchronize(); s=time.perf_counter()-t0
    print(f"RUNS 9070xt bf16 NT {n}^3 {tag} rep{rep}: {2.0*n**3/s/1e12:.3f} TFLOP/s", flush=True)
    del a,b,aa,bb,c; torch.cuda.empty_cache()
try:
    for rep in range(20):
        bench(26624,"dipcheck",rep)
        if rep%5==4: bench(24576,"controlNT",rep//5)
    cells+=2
except Exception as e:
    print(f"WONT 9070xt bf16 dip-recheck: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
