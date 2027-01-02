#!/usr/bin/env python3
"""Lane AR2: 9070 XT BF16 (focus) vehicle variants round 2: baddbmm FIXED (AQ5 WONT was a harness bug - bias must be [8,1,8192] broadcastable, lane passed [8,8192]); addmm grade at 8192 vs fp64; baddbmm timed 3 reps at 8x8192 with the corrected bias. Full-grid run."""
import time, torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
n=8192
try:
    a=torch.randn(8,n,n,device=dev,dtype=torch.bfloat16); b=torch.randn(8,n,n,device=dev,dtype=torch.bfloat16); bias=torch.randn(8,1,n,device=dev,dtype=torch.bfloat16)
    _=torch.baddbmm(bias,a,b); torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(3): c=torch.baddbmm(bias,a,b)
    torch.cuda.synchronize(); secs=(time.perf_counter()-t0)/3
    print(f"RUNS 9070xt bf16 baddbmm-fixed 8x{n}^3: {8*2.0*n**3/secs/1e12:.3f} TFLOP/s ({secs:.2f}s/rep, 3 reps)", flush=True); cells+=1
    del a,b,bias,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 baddbmm-fixed {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    try: torch.cuda.empty_cache()
    except Exception: pass
try:
    a=torch.randn(n,n,device=dev)*0.5; b=torch.randn(n,n,device=dev)*0.5; bias=torch.randn(n,device=dev)
    ref=a.double()@b.double()+bias.double()
    c=torch.addmm(bias.bfloat16(),a.bfloat16(),b.bfloat16())
    err=((c.double()-ref).abs()/ref.abs().clamp(min=1e-6)).mean().item()
    print(f"RUNS 9070xt bf16 addmm grade {n}^3: mean-rel-err={err:.6f}", flush=True); cells+=1
    del a,b,bias,ref,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 addmm grade {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
