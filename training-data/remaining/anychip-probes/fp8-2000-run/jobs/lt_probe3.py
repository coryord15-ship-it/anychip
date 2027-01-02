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
# burn rng like the #445 leg did (4 mk calls + ref)
for _ in range(4): mk(128, 128)
M, K, N = 256, 256, 256
a = mk(M, K); b = mk(N, K)
sa = torch.tensor(rng.uniform(0.5, 1.5, (M, 1)), dtype=torch.float32)
sb = torch.tensor(rng.uniform(0.5, 1.5, (1, N)), dtype=torch.float32)
print('sa', sa.dtype, sa.shape, 'sb', sb.dtype, sb.shape, 'a', a.dtype, 'b', b.dtype)
try:
    o = torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=sa.to(dev), scale_b=sb.to(dev), out_dtype=torch.bfloat16)
    print('verbatim trial OK', o.dtype, o.shape)
except Exception as e:
    print('verbatim trial FAIL:', str(e)[:300])
# variant: scales pre-moved
try:
    o = torch._scaled_mm(a.to(dev), b.to(dev).t(), scale_a=sa.cuda(), scale_b=sb.cuda(), out_dtype=torch.bfloat16)
    print('pre-moved OK')
except Exception as e:
    print('pre-moved FAIL:', str(e)[:300])
