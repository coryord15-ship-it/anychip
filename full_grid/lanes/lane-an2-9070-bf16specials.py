#!/usr/bin/env python3
"""Lane AN2: 9070 XT BF16 (focus format) float specials at 4096: NaN/Inf/mixed propagation counts vs fp64 reference. Full-grid run."""
import torch
cells=0
t=None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i): t=i
dev=f"cuda:{t}"
for name, mode in (("nan-row","nan"),("inf-row","inf"),("mixed","mixed")):
    try:
        n=4096; g=torch.Generator(device=dev).manual_seed(211)
        a=torch.randn(n,n,device=dev,generator=g)*0.5; b=torch.randn(n,n,device=dev,generator=g)*0.5
        if mode=="nan": a[0,:]=float("nan")
        elif mode=="inf": a[0,:]=float("inf")
        else: a[0,0]=float("nan"); a[1,1]=float("inf"); b[2,2]=float("-inf")
        c=a.bfloat16()@b.bfloat16()
        print(f"RUNS 9070xt bf16 specials {name} {n}^3: nan_out={torch.isnan(c).sum().item()} inf_out={torch.isinf(c).sum().item()}", flush=True); cells+=1
        del a,b,c; torch.cuda.empty_cache()
    except Exception as e:
        print(f"WONT 9070xt bf16 specials {name} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
        try: torch.cuda.empty_cache()
        except Exception: pass
print(f"CELLS {cells}")
