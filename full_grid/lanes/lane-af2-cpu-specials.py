#!/usr/bin/env python3
"""Lane AF2: CPU float-specials reference at 1024/2048 for fp32/fp64: NaN/Inf
input propagation counts, the layer-0 anchor the GPU specials lanes grade
against. Full-grid run."""
import torch
cells = 0
for dn, dt in (("fp32", torch.float32), ("fp64", torch.float64)):
    for n in (1024, 2048):
        for kind in ("nan", "inf"):
            try:
                g = torch.Generator().manual_seed(37)
                a = (torch.randn(n, n, generator=g) * 0.5).to(dt)
                b = (torch.randn(n, n, generator=g) * 0.5).to(dt)
                if kind == "nan": a[0, 0] = float("nan")
                else: b[3, 3] = float("inf")
                c = a @ b
                nan = int(torch.isnan(c.double()).sum().item()); inf = int(torch.isinf(c.double()).sum().item())
                print(f"RUNS cpu specials {dn} {kind} {n}^3: nan_out={nan} inf_out={inf} of {n*n}", flush=True)
                cells += 1
                del a, b, c
            except Exception as e:
                print(f"WONT cpu specials {dn} {kind} {n}: {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"CELLS {cells}")
