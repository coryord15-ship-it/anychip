#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, INPUT GPU tranche (PC, torch + Triton lanes).
Cells: 880 (adversarial transfer across lanes), 924 (orientation fragility),
930 (distribution -> pick flip), 949 (each lane's worst family).
Operands range-fitted before casts (session-7 lesson). Shared dequantised
operands per family so lane differences are arithmetic, not cast, effects."""
import json, math, os
import numpy as np
import torch
import triton
import triton.language as tl
OUT = os.path.expanduser('~/fp8-2000-run-out')
RES = {}
def out(n, **kw):
    RES[str(n)] = kw
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:500], flush=True)
dev = 'cuda'
print('device', torch.cuda.get_device_name(0), flush=True)
rng = np.random.default_rng(4242)
M, K, N = 256, 512, 256

def make_A(fam):
    if fam == 'gauss': return rng.standard_normal((M, K)) * 0.7
    if fam == 'uniform': return (rng.random((M, K)) - 0.5) * np.sqrt(12) * 0.7
    if fam == 'laplace': return rng.laplace(0, 0.7 / np.sqrt(2), (M, K))
    if fam == 't3': return rng.standard_t(3, (M, K)) * np.sqrt(1 / 3) * 0.7
    if fam == 'lognormal':
        X = rng.lognormal(0, 1.2, (M, K)); return (X - X.mean()) / X.std() * 0.7
    if fam == 'bimodal':
        X = np.where(rng.random((M, K)) < 0.5, -3, 3) + rng.standard_normal((M, K))
        return X / X.std() * 0.7
    if fam == 'midpoint':  # adversarial: values at e4m3 rounding midpoints in scaled space
        return (rng.integers(1, 100, (M, K)) + 0.5) * 0.01 * np.sign(rng.standard_normal((M, K)))
    if fam == 'outlier':
        A = rng.standard_normal((M, K)) * 0.7; A[:, ::37] *= 60; return A
    raise ValueError(fam)
B0 = rng.standard_normal((K, N)) * 0.4

def quant_torch(x, dt):
    t = torch.tensor(x, dtype=torch.float64, device=dev)
    s = t.abs().max() / 448.0
    q = (t / s).to(dt)
    return q, float(s)

def torch_gemm(A, B):
    Aq, sa = quant_torch(A, torch.float8_e4m3fn)
    Bq, sb = quant_torch(B, torch.float8_e4m3fn)
    # _scaled_mm wants B column-major: pass Bq.t() view of a [N,K] tensor
    Bm = torch.tensor(B.T.copy(), dtype=torch.float64, device=dev)
    sbb = Bm.abs().max() / 448.0
    Bq2 = (Bm / sbb).to(torch.float8_e4m3fn)
    outp = torch._scaled_mm(Aq, Bq2.t(), scale_a=torch.tensor(sa, device=dev), scale_b=torch.tensor(float(sbb), device=dev), out_dtype=torch.float32)
    ref = (Aq.float() * sa) @ (Bq2.float() * float(sbb)).t()
    return outp, ref

@triton.jit
def k_fp8(A, B, C, sa, sb, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
          AT: tl.constexpr, BT: tl.constexpr):
    pm = tl.program_id(0); pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        if AT: a = tl.load(A + (k + rk)[:, None] * M + rm[None, :])  # A stored [K,M]
        else: a = tl.load(A + rm[:, None] * K + (k + rk)[None, :])
        if BT: b = tl.load(B + rn[:, None] * K + (k + rk)[None, :])  # B stored [N,K] -> [BN,BK], trans below
        else: b = tl.load(B + (k + rk)[:, None] * N + rn[None, :])
        if AT: a = tl.trans(a)
        if BT: b = tl.trans(b)
        acc += tl.dot(a.to(tl.float32), b.to(tl.float32))
    c = acc * sa * sb
    tl.store(C + rm[:, None] * N + rn[None, :], c)

def triton_gemm(A, B, orient='NT'):
    Aq, sa = quant_torch(A, torch.float8_e4m3fn)
    Bq, sb = quant_torch(B, torch.float8_e4m3fn)
    Aref = (Aq.float() * sa); Bref = (Bq.float() * sb)
    ref = Aref @ Bref
    if orient == 'NT':   # A [M,K], B as [N,K] storage
        Bs = (torch.tensor(B.T.copy(), dtype=torch.float64, device=dev))
        Bsq, sbb = quant_torch(B.T.copy(), torch.float8_e4m3fn)
        inpA, inpB, AT, BT = Aq, Bsq, False, True
        sb = sbb
    elif orient == 'NN':
        inpA, inpB, AT, BT = Aq, Bq, False, False
    elif orient == 'TN':  # A stored [K,M]
        As = torch.tensor(A.T.copy(), dtype=torch.float64, device=dev)
        Asq, saa = quant_torch(A.T.copy(), torch.float8_e4m3fn)
        inpA, inpB, AT, BT = Asq, Bq, True, False
        sa = saa
    elif orient == 'TT':
        Asq, saa = quant_torch(A.T.copy(), torch.float8_e4m3fn)
        Bsq, sbb = quant_torch(B.T.copy(), torch.float8_e4m3fn)
        inpA, inpB, AT, BT = Asq, Bsq, True, True
        sa, sb = saa, sbb
    C = torch.empty((M, N), dtype=torch.float32, device=dev)
    grid = (M // 64, N // 64)
    k_fp8[grid](inpA, inpB, C, sa, sb, M, N, K, 64, 64, 64, AT, BT)
    return C, ref

def rel(o, ref):
    return float((o.double() - ref.double()).norm() / ref.double().norm())

FAMS = ['gauss', 'uniform', 'laplace', 't3', 'lognormal', 'bimodal', 'outlier']
# 949: each lane's worst family
res = {}
for fam in FAMS:
    A = make_A(fam)
    o_t, ref = torch_gemm(A, B0)
    o_tr, _ = triton_gemm(A, B0, 'NT')
    res[fam] = {'torch': rel(o_t, ref), 'triton': rel(o_tr, ref)}
worst = {lane: max(res, key=lambda f: res[f][lane]) for lane in ('torch', 'triton')}
out(949, by_family=res, worst_family=worst,
    disagreement=float(max(abs(res[f]['torch'] - res[f]['triton']) for f in FAMS)))
# 880: adversarial (midpoint) built against torch; transfer to triton + reverse
Aadv = make_A('midpoint')
o_t, ref = torch_gemm(Aadv, B0); o_tr, _ = triton_gemm(Aadv, B0, 'NT')
out(880, adversarial='midpoint-clustered', torch_adv=rel(o_t, ref), triton_adv=rel(o_tr, ref),
    torch_gauss=res['gauss']['torch'], triton_gauss=res['gauss']['triton'])
# 924: orientation fragility across distributions
res = {}
for fam in ('gauss', 't3', 'outlier'):
    A = make_A(fam)
    res[fam] = {o: rel(triton_gemm(A, B0, o)[0], triton_gemm(A, B0, o)[1]) for o in ('NT', 'NN', 'TN', 'TT')}
out(924, by_family=res)
# 930: does distribution change the picked kernel at fixed shape? (torch profiler kernel names)
res = {}
from torch.profiler import profile, ProfilerActivity
for fam in ('gauss', 't3', 'outlier', 'midpoint'):
    A = make_A(fam)
    torch_gemm(A, B0)  # warm
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3): torch_gemm(A, B0)
        torch.cuda.synchronize()
    names = sorted({e.key for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA})
    res[fam] = names
out(930, kernels_by_family=res, any_difference=len({tuple(v) for v in res.values()}) > 1)
json.dump(RES, open(f'{OUT}/input_gpu1.json', 'w'), default=float)
print('ALL DONE', flush=True)
