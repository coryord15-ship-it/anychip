#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""#538/#539 supplement: aliased output at 1024^3 (256 tiles -> multiple waves,
later waves must re-read operands that earlier waves have overwritten)."""
import json
import numpy as np
import torch
import triton
import triton.language as tl

dev = 'cuda'; E4 = torch.float8_e4m3fn
rng = np.random.default_rng(44100)
def mk(m, k, scale=0.05):
    return torch.tensor(rng.standard_normal((m, k)) * scale, dtype=torch.float64).to(E4).to(dev)

@triton.jit
def _g(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BN)
    pid_m = pid // grid_n; pid_n = pid % grid_n
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(A + rm[:, None] * K + (k0 + rk)[None, :])
        b = tl.load(B + (k0 + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(C + rm[:, None] * N + rn[None, :], acc)

M, N, K = 1024, 1024, 1024
a = mk(M, K); b = mk(K, N)
ref = a.float().cpu().numpy().astype(np.float64) @ b.float().cpu().numpy().astype(np.float64)
def relerr(o):
    o = o.float().cpu().numpy().astype(np.float64)
    return float(np.sqrt(np.mean((o - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
grid = (triton.cdiv(M, 64) * triton.cdiv(N, 64),)
out = {}
# alias over A
raw = torch.zeros(M * N * 4, dtype=torch.uint8, device=dev)
raw[:M * K] = a.view(torch.uint8).reshape(-1)
a_v = raw[:M * K].view(E4).reshape(M, K)
c_v = raw.view(torch.float32).reshape(M, N)
_g[grid](a_v, b, c_v, M, N, K, 64, 64, 32)
out['aliasA_1024'] = relerr(c_v)
# alias over B
raw2 = torch.zeros(M * N * 4, dtype=torch.uint8, device=dev)
raw2[:K * N] = b.view(torch.uint8).reshape(-1)
b_v = raw2[:K * N].view(E4).reshape(K, N)
c_v2 = raw2.view(torch.float32).reshape(M, N)
_g[grid](a, b_v, c_v2, M, N, K, 64, 64, 32)
out['aliasB_1024'] = relerr(c_v2)
print(json.dumps(out))
