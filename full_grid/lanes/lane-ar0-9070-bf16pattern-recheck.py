#!/usr/bin/env python3
"""Lane AR0: S18 CHECK-UP #3b (re-queue of the UNRESOLVED half of AQ0). AQ0 interleaved reps: 24576 NT 134.5 (rep0) then 24.75 stable; 32768 NT 47.3 (rep0) then ~9.8; AP1 blocked reps gave NT 24576 65.449 / NT 32768 47.114 - the rate depends on measurement pattern, UNRESOLVED. This lane separates the patterns cleanly: PHASE A blocked (alloc once per shape, 5 consecutive reps, like AP1) for 24576 NT, 24576 TN, 32768 NN, 32768 NT; PHASE B interleaved (fresh alloc + empty_cache per rep, like AQ0) same shapes; torch version + peak memory recorded per phase. 32768 NN collapse already CONFIRMED in AQ0 - included here as the control. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
print(f"INFO torch={torch.__version__} dev={torch.cuda.get_device_name(t)}", flush=True)
shapes=[(24576,"NT"),(24576,"TN"),(32768,"NN"),(32768,"NT")]
def prep(n,mode):
    a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
    aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
    return a,b,aa,bb
for n,mode in shapes:
    try:
        a,b,aa,bb=prep(n,mode); _=aa@bb; torch.cuda.synchronize()
        for rep in range(5):
            t0=time.perf_counter(); c=aa@bb; torch.cuda.synchronize(); s=time.perf_counter()-t0
            print(f"RUNS 9070xt bf16 patternA-blocked {mode} {n}^3 rep{rep}: {2.0*n**3/s/1e12:.3f} TFLOP/s", flush=True)
        print(f"INFO patternA {mode} {n} peakGiB={torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)
        del a,b,aa,bb,c; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        cells+=1
    except Exception as e:
        print(f"WONT 9070xt bf16 patternA {mode} {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
for rep in range(5):
    for n,mode in shapes:
        try:
            a,b,aa,bb=prep(n,mode)
            if rep==0: _=aa@bb; torch.cuda.synchronize()
            t0=time.perf_counter(); c=aa@bb; torch.cuda.synchronize(); s=time.perf_counter()-t0
            print(f"RUNS 9070xt bf16 patternB-interleaved {mode} {n}^3 rep{rep}: {2.0*n**3/s/1e12:.3f} TFLOP/s", flush=True)
            del a,b,aa,bb,c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt bf16 patternB {mode} {n} rep{rep}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
cells+=len(shapes)
print(f"CELLS {cells}")
