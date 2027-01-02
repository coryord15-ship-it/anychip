#!/usr/bin/env python3
"""Lane AN6: 9070 XT BF16 (focus format) death ladder: NN timed (1 rep) at 20480 and 24576; the size that fails is recorded as the death size. Full-grid run."""
import time, torch
cells=0
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n in (20480, 24576):
    try:
        a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
        t0=time.perf_counter(); c=a@b; torch.cuda.synchronize(); secs=time.perf_counter()-t0
        print(f"RUNS 9070xt bf16 NN {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s, 1 rep)", flush=True); cells+=1
        del a,b,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 NN {n} DEATH-SIZE: {type(e).__name__}: {str(e)[:200]}", flush=True); cells+=1
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
