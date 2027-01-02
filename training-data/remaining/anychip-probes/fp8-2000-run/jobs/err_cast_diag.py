#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import numpy as np
import torch
dev = 'cuda'; E4 = torch.float8_e4m3fn
rng = np.random.default_rng(789)
x = torch.tensor(rng.standard_normal((64, 128)) * 3, dtype=torch.float32, device=dev)
s = float(x.abs().max()) / 400.0
xs = x / s
print('scaled: max', float(xs.abs().max()), 'frac>240:', float((xs.abs() > 240).float().mean()),
      'frac>448:', float((xs.abs() > 448).float().mean()), flush=True)
xq = xs.to(E4)
back = xq.float() * s
print('roundtrip meanabs err:', float((back - x).abs().mean()), 'x meanabs:', float(x.abs().mean()), flush=True)
print('nan codes in xq:', int((xq.view(torch.uint8) == 0x7F).sum() + (xq.view(torch.uint8) == 0xFF).sum()), flush=True)
small = (x / (float(x.abs().max()) / 40.0))
xq2 = small.to(E4)
print('range-40 roundtrip meanabs err:', float((xq2.float() * (float(x.abs().max()) / 40.0) - x).abs().mean()), flush=True)
