#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 9: EMUL #1906 error arm, corrected.
The emul_gpu2 leg passed a transposed B operand to both paths, so both
computed X@W^T and the printed errors (~sqrt(2) vs the X@W reference) are
void. Timings from that leg stand (same shapes/FLOPs). This job recomputes
only the errors with the B operand in the correct orientation."""
import json
import numpy as np
import torch
dev = 'cuda:0'
torch.manual_seed(5)
W = torch.randn((2048, 2048), device=dev) * 0.5
X = torch.randn((512, 2048), device=dev)
Wb = W.reshape(2048, 64, 32)
s4 = Wb.abs().amax(dim=2, keepdim=True) / 7.0
codes = torch.clamp((Wb / s4).round() + 8, 0, 15).to(torch.uint8)
packed = (codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)).contiguous()
def colmajor(t):
    return t.t().contiguous().t()
def int4_path():
    lo = (packed & 0x0F).float() - 8; hi = (packed >> 4).float() - 8
    Wu = torch.stack([lo, hi], dim=-1).reshape(2048, 64, 32) * s4
    Wu = Wu.reshape(2048, 2048)
    sw = Wu.abs().max() / 448.0; sx = X.abs().max() / 448.0
    Wq = (Wu / sw).to(torch.float8_e4m3fn)
    Xq = (X / sx).to(torch.float8_e4m3fn)
    return torch._scaled_mm(Xq, colmajor(Wq), scale_a=sx, scale_b=sw, out_dtype=torch.float32)
def int8_path():
    sw = W.abs().amax(dim=1, keepdim=True) / 127.0
    sx = X.abs().amax(dim=1, keepdim=True) / 127.0
    Wi = (W / sw).round().to(torch.int8); Xi = (X / sx).round().to(torch.int8)
    return torch._int_mm(Xi, colmajor(Wi)).float() * (sx * sw.t())
ref = X @ W
def relerr_t(a, b): return float(torch.sqrt((((a - b) ** 2).sum()) / ((b ** 2).sum())))
print('RESULT 1906fix ' + json.dumps({'err_int4_fp8': round(relerr_t(int4_path(), ref), 5),
                                      'err_int8': round(relerr_t(int8_path(), ref), 5)}), flush=True)
print('DONE', flush=True)
