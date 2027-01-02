#!/usr/bin/env python3
"""Lane AQ0: S18 CHECK-UP #3 of AP1 anomalies. AP1 (3 reps): 24576 NT 65.449 vs TN 123.715; 32768 NN 47.926 / NT 47.114 vs 40960 NN 123.308 TFLOP/s - 32768 collapse and NT-at-24576 deviate >2x from neighbors, FLAGGED. Check-up: interleaved A/B, 5 reps each, alloc/free per rep so all shapes fit; neighbor rung 28672 NN included. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
shapes=[(24576,"NT"),(24576,"TN"),(32768,"NN"),(32768,"NT"),(40960,"NN"),(28672,"NN")]
for rep in range(5):
    for n,mode in shapes:
        try:
            a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
            aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
            if rep==0: _=aa@bb; torch.cuda.synchronize()
            t0=time.perf_counter(); c=aa@bb; torch.cuda.synchronize(); s=time.perf_counter()-t0
            print(f"RUNS 9070xt bf16 death-recheck {mode} {n}^3 rep{rep}: {2.0*n**3/s/1e12:.3f} TFLOP/s", flush=True)
            del a,b,aa,bb,c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt bf16 death-recheck {mode} {n}^3 rep{rep}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
cells=len(shapes)
print(f"CELLS {cells}")
