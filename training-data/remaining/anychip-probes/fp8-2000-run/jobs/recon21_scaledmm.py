#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 5 recon21: isolate why accum_lane's _scaled_mm call fails
('Only multiplication of row-major and column-major matrices is supported')
while scale_lab2's identical-looking call worked. Variants: proven
construction at proven sizes; proven construction at lane sizes; lane
construction at proven sizes. Prints strides for each operand."""
import numpy as np
import torch
dev = 'cuda'

def attempt(tag, A, B, sa, sb):
    try:
        out = torch._scaled_mm(A, B, scale_a=torch.tensor(sa, device=dev),
                               scale_b=torch.tensor(sb, device=dev), out_dtype=torch.float32)
        print(f'{tag}: OK out {tuple(out.shape)} A strides {A.stride()} B strides {B.stride()}', flush=True)
        return True
    except Exception as e:
        print(f'{tag}: FAIL {str(e)[:120]} A strides {A.stride()} contig {A.is_contiguous()} B strides {B.stride()} contig {B.is_contiguous()}', flush=True)
        return False

# variant 1: scale_lab2 proven construction, proven sizes
torch.manual_seed(0)
A = torch.randn(64, 128, device=dev) * 0.05
B = torch.randn(128, 32, device=dev) * 0.05
sa, sb = 0.01, 0.02
Aq = (A / sa).to(torch.float8_e4m3fn)
Bkn = (B / sb).t().contiguous()
Bq = Bkn.to(torch.float8_e4m3fn).t()
attempt('v1 proven/proven', Aq, Bq, sa, sb)

# variant 2: proven construction, lane sizes (256, 1024, 256)
A2 = torch.randn(256, 1024, device=dev) * 0.05
B2 = torch.randn(1024, 256, device=dev) * 0.05
Aq2 = (A2 / sa).to(torch.float8_e4m3fn)
Bkn2 = (B2 / sb).t().contiguous()
Bq2 = Bkn2.to(torch.float8_e4m3fn).t()
attempt('v2 proven/lane-sizes', Aq2, Bq2, sa, sb)

# variant 3: lane construction (CPU float64 -> fp8 -> .to(dev), .t() on device), proven sizes
rng = np.random.default_rng(0)
A64 = rng.standard_normal((64, 128)); B64 = rng.standard_normal((128, 32))
At = torch.tensor(A64 / sa, dtype=torch.float64).to(torch.float8_e4m3fn)
BtNK = torch.tensor(B64.T / sb, dtype=torch.float64).to(torch.float8_e4m3fn)
attempt('v3 lane/proven-sizes', At.to(dev), BtNK.to(dev).t(), sa, sb)

# variant 4: lane construction at lane sizes
A64b = rng.standard_normal((256, 1024)); B64b = rng.standard_normal((1024, 256))
Atb = torch.tensor(A64b / sa, dtype=torch.float64).to(torch.float8_e4m3fn)
BtNKb = torch.tensor(B64b.T / sb, dtype=torch.float64).to(torch.float8_e4m3fn)
attempt('v4 lane/lane-sizes', Atb.to(dev), BtNKb.to(dev).t(), sa, sb)
print('RECON21 DONE', flush=True)
