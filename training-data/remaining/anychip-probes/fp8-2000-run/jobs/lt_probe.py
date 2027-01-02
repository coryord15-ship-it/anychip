#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import numpy as np, torch
dev = 'cuda'; E4 = torch.float8_e4m3fn
rng = np.random.default_rng(441)
def mk(m, k):
    return torch.tensor(rng.standard_normal((m, k)) * 0.05, dtype=torch.float64).to(E4)
for (M, K, N) in ((256, 256, 256), (512, 512, 512), (2048, 4096, 2048)):
    a = mk(M, K); b = mk(N, K)
    sa = torch.tensor(rng.uniform(0.5, 1.5, (M, 1)), dtype=torch.float32).to(dev)
    sb = torch.tensor(rng.uniform(0.5, 1.5, (1, N)), dtype=torch.float32).to(dev)
    for odt in (torch.bfloat16, torch.float16):
        try:
            o = torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=sa, scale_b=sb, out_dtype=odt)
            print(M, K, N, odt, 'OK', o.dtype)
        except Exception as e:
            print(M, K, N, odt, 'FAIL', str(e)[:200])
