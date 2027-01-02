#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, MIXED GPU tranche: 1093, 1109, 1165, 1176, 1187, 1188."""
import json, os
import numpy as np
import torch
import triton
import triton.language as tl
OUT = os.path.expanduser('~/fp8-2000-run-out')
RES = {}
def out(n, **kw):
    RES[str(n)] = kw
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:420], flush=True)
dev = 'cuda'
def bench(fn, reps=30):
    fn(); torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(reps): fn()
    t1.record(); torch.cuda.synchronize()
    return t0.elapsed_time(t1) / reps
rng = np.random.default_rng(31)
M, K, N = 512, 1024, 512
A = torch.tensor(rng.standard_normal((M, K)) * 0.7, dtype=torch.float32, device=dev)
B = torch.tensor(rng.standard_normal((K, N)) * 0.5, dtype=torch.float32, device=dev)
def q8(t):
    s = t.abs().max() / 448.0
    return (t / s).to(torch.float8_e4m3fn), s
def qi8(t):
    s = t.abs().max() / 127.0
    return (t / s).round().clamp(-127, 127).to(torch.int8), s
def smm(Aq, sa, Bq, sb):
    return torch._scaled_mm(Aq, Bq, scale_a=sa, scale_b=sb, out_dtype=torch.float32)
Aq, sa = q8(A)
Bm = B.t().contiguous(); Bq, sb = q8(Bm)
# ---- 1093: FP8 x INT8 existence
exists = {}
try:
    Bi, _sbi = qi8(Bm)
    torch._scaled_mm(Aq, Bi.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
    exists['scaled_mm_fp8_int8'] = True
except Exception as e:
    exists['scaled_mm_fp8_int8'] = False; exists['error'] = str(e)[:120]
try:
    Ai, _s1 = qi8(A); Bi2, _s2 = qi8(B)
    r = torch._int_mm(Ai, Bi2)
    exists['int_mm_int8'] = True
except Exception as e:
    exists['int_mm_int8'] = False
# fallback: dequantise int8 activations to fp8, then fp8 gemm
def fallback():
    Ai, sai = qi8(A)
    Adq = Ai.float() * sai
    Aq2, sa2 = q8(Adq)
    return smm(Aq2, sa2, Bq.t(), sb)
t_fp8 = bench(lambda: smm(Aq, sa, Bq.t(), sb))
t_fb = bench(fallback)
ref = (A.double() @ B.double())
o_fb = fallback()
out(1093, exists=exists, fp8_fp8_ms=t_fp8, dequant_fallback_ms=t_fb,
    fallback_err=float((o_fb.double() - ref).norm() / ref.norm()),
    fp8_err=float((smm(Aq, sa, Bq.t(), sb).double() - ref).norm() / ref.norm()))
# ---- 1176: mixed FP8 weights x INT8 activations route cost vs both-native routes
def int_route():
    Ai, sai = qi8(A); Bi2, sbi = qi8(B)
    return torch._int_mm(Ai, Bi2).float() * (sai * sbi)
t_int = bench(int_route)
out(1176, fp8_ms=t_fp8, int8_ms=t_int, fallback_ms=t_fb,
    int_err=float((int_route().double() - ref).norm() / ref.norm()))
# ---- 1109: fused silu+cast vs separate ops
X = torch.tensor(rng.standard_normal((2048, 2048)), dtype=torch.bfloat16, device=dev)
@triton.jit
def k_fused(X, O, s, N, B: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    x = tl.load(X + offs, mask=offs < N).to(tl.float32)
    y = x / (1.0 + tl.exp(-x))
    tl.store(O + offs, (y / s).to(tl.float8e4nv), mask=offs < N)
def fused():
    O = torch.empty(X.numel(), dtype=torch.float8_e4m3fn, device=dev)
    s = 0.01
    k_fused[(triton.cdiv(X.numel(), 1024),)](X, O, s, X.numel(), 1024)
    return O
def separate():
    Y = torch.nn.functional.silu(X.float())
    return (Y / 0.01).to(torch.float8_e4m3fn)
out(1109, fused_ms=bench(fused, 20), separate_ms=bench(separate, 20),
    bit_identical=bool(torch.equal(fused().view(torch.uint8), separate().view(torch.uint8))))
# ---- 1165: fused epilogue (GEMM+bias+silu in Triton) vs unfused
@triton.jit
def k_epi(A, B, Bias, C, sa, sb, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0); pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(A + rm[:, None] * K + (k + rk)[None, :])
        b = tl.load(B + rn[:, None] * K + (k + rk)[None, :])
        acc += tl.dot(a.to(tl.float32), tl.trans(b).to(tl.float32))
    bias = tl.load(Bias + rn)
    y = acc * sa * sb + bias[None, :]
    y = y / (1.0 + tl.exp(-y))
    tl.store(C + rm[:, None] * N + rn[None, :], y)
bias = torch.tensor(rng.standard_normal(N), dtype=torch.float32, device=dev)
def fused_epi():
    C = torch.empty((M, N), dtype=torch.float32, device=dev)
    k_epi[(M // 64, N // 64)](Aq, Bq, bias, C, float(sa), float(sb), M, N, K, 64, 64, 64)
    return C
def unfused():
    O = smm(Aq, sa, Bq.t(), sb)
    return torch.nn.functional.silu(O + bias)
of, ou = fused_epi(), unfused()
out(1165, max_abs_diff=float((of - ou).abs().max()), rel_diff=float((of - ou).norm() / ou.norm()),
    fused_ms=bench(fused_epi), unfused_ms=bench(unfused))
# ---- 1187/1188: conversion overhead vs kernel size, two lanes (torch _scaled_mm; triton fp8)
@triton.jit
def k_fp8(A, B, C, sa, sb, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0); pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(A + rm[:, None] * K + (k + rk)[None, :])
        b = tl.load(B + (k + rk)[:, None] * N + rn[None, :])
        acc += tl.dot(a.to(tl.float32), b.to(tl.float32))
    tl.store(C + rm[:, None] * N + rn[None, :], acc * sa * sb)
res = {}
for sz in (64, 128, 256, 512, 1024, 2048):
    m = k = n = sz
    a = torch.tensor(rng.standard_normal((m, k)) * 0.7, dtype=torch.bfloat16, device=dev)
    b = torch.tensor(rng.standard_normal((k, n)) * 0.5, dtype=torch.bfloat16, device=dev)
    t_bf16 = bench(lambda: a @ b, 20)
    def fp8inside():
        Aq2, sa2 = q8(a.float()); Bm2 = b.float().t().contiguous(); Bq2, sb2 = q8(Bm2)
        O = smm(Aq2, sa2, Bq2.t(), sb2)
        return O.to(torch.bfloat16)
    t_fp8 = bench(fp8inside, 20)
    def tr():
        Aq2, sa2 = q8(a.float()); Bq2, sb2 = q8(b.float())
        C = torch.empty((m, n), dtype=torch.float32, device=dev)
        k_fp8[(m // 64, n // 64)](Aq2, Bq2, C, float(sa2), float(sb2), m, n, k, 64, 64, 64)
        return C.to(torch.bfloat16)
    t_tr = bench(tr, 20) if sz >= 64 else None
    res[str(sz)] = {'bf16_ms': t_bf16, 'fp8inside_torch_ms': t_fp8, 'fp8inside_triton_ms': t_tr}
out(1187, by_size=res)
cross_t = next((s for s in ('128', '256', '512', '1024', '2048') if res[s]['fp8inside_torch_ms'] < res[s]['bf16_ms']), None)
cross_tr = next((s for s in ('128', '256', '512', '1024', '2048') if res[s]['fp8inside_triton_ms'] and res[s]['fp8inside_triton_ms'] < res[s]['bf16_ms']), None)
out(1188, torch_lane_crossover=cross_t, triton_lane_crossover=cross_tr)
json.dump(RES, open(f'{OUT}/mixed_gpu1.json', 'w'), default=float)
print('ALL DONE', flush=True)
