#!/usr/bin/env python3
"""Lane AF1: 9070 XT float-specials DEPTH at 2048: fp16/bf16/fp32 GEMMs fed
NaN / +Inf / mixed NaN+Inf inputs; NaN and Inf output counts recorded per
dtype (propagation is the grade). Extends lane Q (1024 sweep) to depth size.
Full-grid run."""
import torch
t = None
for i in range(torch.cuda.device_count()):
    if "9070" in torch.cuda.get_device_name(i):
        t = i
dev = f"cuda:{t}"
cells = 0
for dn, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32)):
    for kind in ("nan", "inf", "mixed"):
        try:
            n = 2048
            g = torch.Generator(device="cpu").manual_seed(31)
            a = (torch.randn(n, n, generator=g) * 0.5).to(dtype=dt, device=dev)
            b = (torch.randn(n, n, generator=g) * 0.5).to(dtype=dt, device=dev)
            if kind in ("nan", "mixed"):
                a[0, 0] = float("nan"); a[5, 7] = float("nan")
            if kind in ("inf", "mixed"):
                b[3, 3] = float("inf")
            c = a @ b
            torch.cuda.synchronize()
            nan = int(torch.isnan(c.float()).sum().item()); inf = int(torch.isinf(c.float()).sum().item())
            print(f"RUNS 9070xt specials {dn} {kind} {n}^3: nan_out={nan} inf_out={inf} of {n*n}", flush=True)
            cells += 1
            del a, b, c; torch.cuda.empty_cache()
        except Exception as e:
            print(f"WONT 9070xt specials {dn} {kind}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            try: torch.cuda.empty_cache()
            except Exception: pass
print(f"CELLS {cells}")
