#!/usr/bin/env python3
"""Lane AV0: S18 CHECK-UP retry for AT1's 26624 NT rep7 dip to 38.121 TFLOP/s. AU0 crashed before any cell: torch.cuda.clock_rate() raises ModuleNotFoundError (amdsmi not installed) despite hasattr passing - harness bug, no result recorded. This retry gets sclk from rocm-smi instead, then: 26624 NT 20 blocked reps, interleaved A/B with 24576 NT control every 5 reps. Verdict: dip recurs -> stays flagged; clean 20 -> ARTIFACT (transient). Full-grid run."""
import time, torch, subprocess
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
clk="n/a"
try:
    out=subprocess.run(["rocm-smi","--showclocks"],capture_output=True,text=True,timeout=30).stdout
    import re
    m=re.search(r"sclk.*?(\d+)\s*Mhz", out, re.I)
    clk=(m.group(1)+" MHz") if m else "n/a"
except Exception as e:
    clk=f"unavailable ({type(e).__name__})"
print(f"INFO dip-recheck2 config: torch={torch.__version__} dev={torch.cuda.get_device_name(t)} sclk={clk}", flush=True)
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
    print(f"WONT 9070xt bf16 dip-recheck2: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
