#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import numpy as np, torch
dev = 'cuda'; E4 = torch.float8_e4m3fn
rng = np.random.default_rng(441)
def mk(m, k, scale=0.05):
    return torch.tensor(rng.standard_normal((m, k)) * scale, dtype=torch.float64).to(E4)
M, K, N = 256, 256, 256
a = mk(M, K); b = mk(N, K)
sa = torch.tensor(rng.uniform(0.5, 1.5, (M, 1)), dtype=torch.float32)
sb = torch.tensor(rng.uniform(0.5, 1.5, (1, N)), dtype=torch.float32)
o = torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=sa.to(dev), scale_b=sb.to(dev), out_dtype=torch.bfloat16)
ov = o.float().cpu().numpy().astype(np.float64)
A = a.float().numpy().astype(np.float64); B = b.float().numpy().astype(np.float64)
sav = sa.numpy(); sbv = sb.numpy()
def rel(x, r): return float(np.sqrt(np.mean((x - r) ** 2)) / np.sqrt(np.mean(r ** 2)))
ref_correct = (A * sav) @ (B * sbv.T).T          # sb per output column (B row)
ref_wrongaxis = (A * sav) @ (B * sbv).T          # sb broadcast along K (the buggy ref)
ref_sa_wrong = (A * sav.T) @ (B * sbv.T).T if False else None
# also: sa applied along K of A? sa is (M,1); wrong-axis variant for A: scale A columns by sa[:K,0]-ish not possible; try sb along rows of A^T etc.
print('vs correct-axis ref:', rel(ov, ref_correct))
print('vs K-axis-sb ref:  ', rel(ov, ref_wrongaxis))
# variant: scales swapped (sa on B side, sb on A side)
ref_swap = (A * sbv.T) @ (B * sav).T if sbv.T.shape == A.shape[:1] + (1,) else None
print('vs swapped ref:', rel(ov, ref_swap) if ref_swap is not None else 'n/a')
# variant: no sb at all / no sa at all
print('vs sa-only ref:', rel(ov, (A * sav) @ B.T))
print('vs sb-only ref:', rel(ov, A @ (B * sbv.T).T))
print('vs unscaled ref:', rel(ov, A @ B.T))
