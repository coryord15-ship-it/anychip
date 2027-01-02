#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""#384: identical-value dot (448 x 448, K=8192) — fp32 rounding fingerprint of
the reduction order. Lane outputs compared against fp64-exact and fp32
simulations of serial / pairwise-tree / blocked-64 / blocked-256 orders."""
import json, time
import numpy as np
import torch
import triton
import triton.language as tl

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/edge_384.json'
def prog(m): print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
dev = 'cuda'
E4 = torch.float8_e4m3fn
prog(f'device {torch.cuda.get_device_name(0)}')

K = 8192
v = np.float32(448.0 * 448.0)   # every product identical: 200704
prods = np.full(K, v, dtype=np.float32)
exact = float(np.float64(v) * K)
def serial(p):
    s = np.float32(0)
    for x in p: s = np.float32(s + x)
    return float(s)
def tree(p):
    p = p.copy()
    while len(p) > 1:
        if len(p) % 2: p = np.concatenate([p, [np.float32(0)]])
        p = (p[0::2] + p[1::2]).astype(np.float32)
    return float(p[0])
def blocked(p, bs):
    s = np.float32(0)
    for i in range(0, len(p), bs):
        blk = np.float32(0)
        for x in p[i:i + bs]: blk = np.float32(blk + x)
        s = np.float32(s + blk)
    return float(s)
sims = {'serial': serial(prods), 'pairwise_tree': tree(prods),
        'blocked64': blocked(prods, 64), 'blocked256': blocked(prods, 256)}

M, N = 16, 16
ac = np.full((M, K), 0x7E, dtype=np.uint8)
bc = np.full((N, K), 0x7E, dtype=np.uint8)
a = torch.from_numpy(ac.copy()).view(E4).to(dev)
b = torch.from_numpy(bc.copy()).view(E4).to(dev)
out = torch._scaled_mm(a, b.t(), scale_a=torch.tensor(1.0, device=dev),
                       scale_b=torch.tensor(1.0, device=dev), out_dtype=torch.float32)
lane = float(out.cpu().numpy()[0, 0])

@triton.jit
def _gemm(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        aa = tl.load(A + rm[:, None] * K + (k0 + rk)[None, :])
        bb = tl.load(B + (k0 + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(aa, bb, acc)
    tl.store(C + rm[:, None] * N + rn[None, :], acc)
bt = torch.from_numpy(np.ascontiguousarray(bc.T.copy())).view(E4).to(dev)
c = torch.empty((M, N), device=dev, dtype=torch.float32)
_gemm[(1, 1)](a, bt, c, M, N, K, 16, 16, 32)
lane_tr = float(c.cpu().numpy()[0, 0])

R = {'384': {'product': float(v), 'K': K, 'fp64_exact': exact,
             'fp32_simulated_orders': sims,
             'torch_scaled_mm_out': lane, 'triton_out': lane_tr,
             'torch_matches': [k for k, s in sims.items() if s == lane],
             'triton_matches': [k for k, s in sims.items() if s == lane_tr],
             'all_sims_equal': len(set(sims.values())) == 1}}
json.dump(R, open(OUT, 'w'), indent=1)
prog(f"#384 exact={exact} sims={sims} torch={lane} matches={R['384']['torch_matches']} triton={lane_tr} matches={R['384']['triton_matches']}")
prog('EDGE 384 DONE')
