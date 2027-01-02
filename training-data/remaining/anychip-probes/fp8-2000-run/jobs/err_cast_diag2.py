#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import numpy as np
import torch
dev = 'cuda'; E4 = torch.float8_e4m3fn
rng = np.random.default_rng(789)
def q2(x):
    s = float(x.abs().max()) / 400.0
    return (x / s).to(E4), s
xm = torch.tensor(rng.standard_normal((64, 128)) * 3, dtype=torch.float32, device=dev)
Wm = torch.tensor(rng.standard_normal((128, 128)) * 3, dtype=torch.float32, device=dev)
xq, sx = q2(xm); Wq, sW = q2(Wm)
print('xm roundtrip:', float((xq.float() * sx - xm).abs().mean()), flush=True)
print('Wm roundtrip:', float((Wq.float() * sW - Wm).abs().mean()), 'Wm meanabs:', float(Wm.abs().mean()), flush=True)
X = xq.float() * sx; W = Wq.float() * sW
ref = xm @ Wm
p1 = X @ W.t()
print('X@W.t() err:', float((p1 - ref).abs().mean()), 'ref meanabs:', float(ref.abs().mean()), flush=True)
p2 = torch.mm(X, W.t())
print('mm err:', float((p2 - ref).abs().mean()), flush=True)
print('corr X vs xm:', float(torch.corrcoef(torch.stack([X.ravel(), xm.ravel()]))[0, 1]), flush=True)
print('corr W vs Wm:', float(torch.corrcoef(torch.stack([W.ravel(), Wm.ravel()]))[0, 1]), flush=True)
