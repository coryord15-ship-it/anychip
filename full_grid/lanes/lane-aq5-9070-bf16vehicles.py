#!/usr/bin/env python3
"""Lane AQ5: 9070 XT BF16 (focus) GEMM vehicle variants at 8192: addmm, baddbmm (batch 8), F.linear timed 3 reps each; torch._scaled_mm bf16 attempt (WONT recorded if unsupported). Full-grid run."""
import time, torch
import torch.nn.functional as F
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
n=8192
try:
    a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(n,n,device=dev,dtype=torch.bfloat16); bias=torch.randn(n,device=dev,dtype=torch.bfloat16)
    _=torch.addmm(bias,a,b); torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(3): c=torch.addmm(bias,a,b)
    torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
    print(f"RUNS 9070xt bf16 addmm {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
    del a,b,bias,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 addmm {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    try: torch.cuda.empty_cache()
    except Exception: pass
try:
    a=torch.randn(8,n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(8,n,n,device=dev,dtype=torch.bfloat16); bias=torch.randn(8,n,device=dev,dtype=torch.bfloat16)
    _=torch.baddbmm(bias,a,b); torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(3): c=torch.baddbmm(bias,a,b)
    torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
    print(f"RUNS 9070xt bf16 baddbmm 8x{n}^3: {8*2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
    del a,b,bias,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 baddbmm {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    try: torch.cuda.empty_cache()
    except Exception: pass
try:
    a=torch.randn(n,n,device=dev,dtype=torch.bfloat16); w=torch.randn(n,n,device=dev,dtype=torch.bfloat16)
    _=F.linear(a,w); torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(3): c=F.linear(a,w)
    torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
    print(f"RUNS 9070xt bf16 linear {n}^3: {2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
    del a,w,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 linear {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    try: torch.cuda.empty_cache()
    except Exception: pass
try:
    a=torch.randn(1024,1024,device=dev,dtype=torch.bfloat16); b=torch.randn(1024,1024,device=dev,dtype=torch.bfloat16)
    sa=torch.tensor(1.0,device=dev); sb=torch.tensor(1.0,device=dev)
    c,_=torch._scaled_mm(a,b.t(),scale_a=sa,scale_b=sb,out_dtype=torch.bfloat16); torch.cuda.synchronize()
    print(f"RUNS 9070xt bf16 _scaled_mm 1024^3 attempt ok", flush=True); cells+=1
    del a,b,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 _scaled_mm 1024 attempt: {type(e).__name__}: {str(e)[:200]}", flush=True); cells+=1
    try: torch.cuda.empty_cache()
    except Exception: pass
print(f"CELLS {cells}")
