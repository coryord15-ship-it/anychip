#!/usr/bin/env python3
"""Lane AS2: 9070 XT BF16 TN 24576 transition check - AR0 patternA blocked TN reps ran 106.597/106.991/107.535 then jumped to 134.702/134.509 at reps 3-4. This lane runs TN 24576 blocked for 10 consecutive reps with NT 24576 as interleaved control (also 10 reps, separate allocations, no empty_cache between reps of a shape), to map whether/when the TN rate transitions. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for mode in ("TN","NT"):
    try:
        n=24576; a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
        aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
        _=aa@bb; torch.cuda.synchronize()
        for rep in range(10):
            t0=time.perf_counter(); c=aa@bb; torch.cuda.synchronize(); s=time.perf_counter()-t0
            print(f"RUNS 9070xt bf16 {mode} {n}^3 blocked rep{rep}: {2.0*n**3/s/1e12:.3f} TFLOP/s", flush=True)
        cells+=1; del a,b,aa,bb,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 {mode} 24576 transition: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
