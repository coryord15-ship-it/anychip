#!/usr/bin/env python3
"""Lane AU3: 9070 XT BF16 orientation grades: NT and TN grades at 8192 vs fp64 tiled reference, plus TT grade at 12288. Full-grid run."""
import torch
cells=0; t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for n,mode in ((8192,"NT"),(8192,"TN"),(12288,"TT")):
    try:
        rb=4096; g=torch.Generator(device=dev).manual_seed(433+n)
        a=torch.randn(n,n,device=dev,generator=g)*0.5; b=torch.randn(n,n,device=dev,generator=g)*0.5
        aa=a.t().contiguous() if mode[0]=="T" else a; bb=b.t().contiguous() if mode[1]=="T" else b
        c=aa.bfloat16()@bb.bfloat16()
        se=0.0; cnt=0
        ad=a.t() if mode[0]=="T" else a; bd=b.t() if mode[1]=="T" else b
        for j in range(n//rb):
            ref=ad[j*rb:(j+1)*rb].double()@bd.double()
            d=(c[j*rb:(j+1)*rb].double()-ref)
            se+=(d.abs()/ref.abs().clamp(min=1e-6)).sum().item(); cnt+=ref.numel()
            del ref,d
        print(f"RUNS 9070xt bf16 {mode} grade {n}^3: mean-rel-err={se/cnt:.6f}", flush=True); cells+=1
        del a,b,aa,bb,c,ad,bd; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 {mode} grade {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
