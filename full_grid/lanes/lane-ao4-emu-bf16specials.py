#!/usr/bin/env python3
"""Lane AO4: BF16 (focus) emulation-track float specials at 4096 for 5700/iGPU/CPU (native WONT rc=-11 on record, AK6/AN4): does bf16-truncation emulation propagate NaN/Inf or erase them? Graded counts vs native-path expectation. Full-grid run."""
import torch
cells=0
def emu(x): return x.bfloat16().float()
for name,mode in (("nan-row","nan"),("inf-row","inf"),("mixed","mixed")):
    try:
        n=4096; g=torch.Generator().manual_seed(211)
        a=torch.randn(n,n,generator=g)*0.5; b=torch.randn(n,n,generator=g)*0.5
        if mode=="nan": a[0,:]=float("nan")
        elif mode=="inf": a[0,:]=float("inf")
        else: a[0,0]=float("nan"); a[1,1]=float("inf"); b[2,2]=float("-inf")
        c=emu(a)@emu(b)
        print(f"EMU-RUNS emu-bf16 specials {name} {n}^3: nan_out={torch.isnan(c).sum().item()} inf_out={torch.isinf(c).sum().item()}", flush=True); cells+=1
        del a,b,c
    except Exception as e:
        print(f"EMU-WONT emu-bf16 specials {name} 4096: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
