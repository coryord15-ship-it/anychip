#!/usr/bin/env python3
"""Lane AP0: S18 CHECK-UP of AO2 skinny-rect result. AO2: bf16 rect 1024x16384x1024 = 58.761 TFLOP/s vs sibling 16384x1024x16384 = 102.727 (2 reps class, single measurement each) - deviates ~1.75-2.2x from comparables, FLAGGED. Check-up: interleaved A/B/A/B, 5 reps each shape, plus neighbors 2048x16384x2048 and 1024x8192x1024. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
shapes=[("(1024x16384)x1024",1024,16384,1024),("(16384x1024)x16384",16384,1024,16384),("(2048x16384)x2048",2048,16384,2048),("(1024x8192)x1024",1024,8192,1024)]
data={}
for name,m,k,n in shapes:
    try:
        data[name]=(torch.randn(m,k,device=dev,dtype=torch.bfloat16), torch.randn(k,n,device=dev,dtype=torch.bfloat16), 2.0*m*k*n)
        _=data[name][0]@data[name][1]; torch.cuda.synchronize()
    except Exception as e:
        print(f"WONT 9070xt bf16 rect-recheck {name}: {type(e).__name__}: {str(e)[:200]}", flush=True)
for rep in range(5):
    for name,m,k,n in shapes:
        if name not in data: continue
        a,b,fl=data[name]
        t0=time.perf_counter(); c=a@b; torch.cuda.synchronize(); s=time.perf_counter()-t0
        print(f"RUNS 9070xt bf16 rect-recheck {name} rep{rep}: {fl/s/1e12:.3f} TFLOP/s", flush=True)
        del c
    torch.cuda.empty_cache()
cells=len([s for s in shapes if s[0] in data])
print(f"CELLS {cells}")
