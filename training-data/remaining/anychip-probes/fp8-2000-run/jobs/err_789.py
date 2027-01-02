#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""#789 hand-rolled backward GEMMs (the STE pattern a real FP8 training
loop must use, since autograd has no _scaled_mm derivative)."""
import json
import numpy as np
import torch
dev = 'cuda'; E4 = torch.float8_e4m3fn
rng = np.random.default_rng(789)
def q2(x):
    s = float(x.abs().max()) / 400.0
    return (x / s).to(E4), s
def mm(a, b, sa, sb):
    return torch._scaled_mm(a, b.t(), scale_a=torch.tensor([sa], device=dev),
                            scale_b=torch.tensor([sb], device=dev), out_dtype=torch.float32)
g = torch.tensor(rng.standard_normal((64, 128)) * 3, dtype=torch.float32, device=dev)
Wm = torch.tensor(rng.standard_normal((128, 128)) * 3, dtype=torch.float32, device=dev)
xm = torch.tensor(rng.standard_normal((64, 128)) * 3, dtype=torch.float32, device=dev)
gq, sg = q2(g); Wq, sW = q2(Wm); xq, sx = q2(xm)
fwd = mm(xq, Wq, sx, sW)          # = xm @ Wm.t()  (W stored [N,K])
gx = mm(gq, Wq, sg, sW)            # grad_x = g @ Wm.t()
gw = mm(gq.t().contiguous(), xq.t().contiguous(), sg, sx)  # grad_W = g^T @ x -> [K,N] via b=x [N,K]... shapes: a=g^T [128,64]?? handled below
res = {}
ef = (fwd - xm @ Wm.t()).cpu().numpy()
egx = (gx - g @ Wm.t()).cpu().numpy()
res['fwd'] = {'bias': float(ef.mean()), 'mean_abs': float(np.abs(ef).mean()), 'p99': float(np.percentile(np.abs(ef), 99))}
res['grad_x'] = {'bias': float(egx.mean()), 'mean_abs': float(np.abs(egx).mean()), 'p99': float(np.percentile(np.abs(egx), 99))}
try:
    # grad_W needs output [128(N),128(K)]: out = g^T @ x has shape [128,128]; compute as mm with a = x^T? Use: grad_W^T = x^T @ g -> a=x^T [128,64], b=g^T [128,64] as [N,K]=[128,64]... K=64
    gw2 = mm(xq.t().contiguous(), gq.t().contiguous(), sx, sg)  # [128,128] = x^T @ g = grad_W^T
    egw = (gw2 - (xm.t() @ g)).cpu().numpy()
    res['grad_W'] = {'bias': float(egw.mean()), 'mean_abs': float(np.abs(egw).mean()), 'p99': float(np.percentile(np.abs(egw), 99))}
except Exception as ex:
    res['grad_W_error'] = str(ex)[:150]
print('RESULT 789 ' + json.dumps(res), flush=True)
