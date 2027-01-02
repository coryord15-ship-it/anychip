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
ref = xm @ Wm
deq = xq.float() * sx @ (Wq.float() * sW).t()
print('dequant-product meanabs err:', float((deq - ref).abs().mean()), flush=True)
o = torch._scaled_mm(xq, Wq.t(), scale_a=torch.tensor([sx], device=dev), scale_b=torch.tensor([sW], device=dev), out_dtype=torch.float32)
print('scaled_mm meanabs err:', float((o - ref).abs().mean()), flush=True)
o2 = torch._scaled_mm(xq.contiguous(), Wq.t().contiguous(), scale_a=torch.tensor([sx], device=dev), scale_b=torch.tensor([sW], device=dev), out_dtype=torch.float32)
print('scaled_mm (both contiguous) meanabs err:', float((o2 - ref).abs().mean()), flush=True)
print('xq stride:', xq.stride(), 'Wq.t stride:', Wq.t().stride(), flush=True)
