#!/usr/bin/env python3
"""Lane AV3: 9070 XT BF16 NN grade at 20480 vs fp64 tiled reference (extends AT3's grade ladder 12288/16384 one rung up). Full-grid run."""
import torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
n=20480
try:
    rb=4096; g=torch.Generator(device=dev).manual_seed(451+n)
    a=torch.randn(n,n,device=dev,generator=g)*0.5; b=torch.randn(n,n,device=dev,generator=g)*0.5
    c=a.bfloat16()@b.bfloat16()
    se=0.0; cnt=0
    for j in range(n//rb):
        ref=a[j*rb:(j+1)*rb].double()@b.double()
        d=(c[j*rb:(j+1)*rb].double()-ref)
        se+=(d.abs()/ref.abs().clamp(min=1e-6)).sum().item(); cnt+=ref.numel()
        del ref,d
    print(f"RUNS 9070xt bf16 NN grade {n}^3: mean-rel-err={se/cnt:.6f}", flush=True); cells+=1
    del a,b,c; torch.cuda.empty_cache()
except Exception as e:
    print(f"WONT 9070xt bf16 grade {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
