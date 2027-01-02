#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, CONV GPU timing tranche: 1205, 1218, 1241, 1258, 1273, 1277."""
import json, os
import numpy as np
import torch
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
rng = np.random.default_rng(88)
def cast(t):
    s = t.abs().max() / 448.0
    return (t / s).to(torch.float8_e4m3fn)
# 1258 + 1241: conversion time per element vs size (incl. tiny bias-sized tensors)
res = {}
for name, shape in (('bias_512', (512,)), ('norm_4096', (4096,)), ('small_64x64', (64, 64)),
                    ('med_512x512', (512, 512)), ('big_4096x4096', (4096, 4096))):
    t = torch.tensor(rng.standard_normal(shape), dtype=torch.bfloat16, device=dev)
    ms = bench(lambda: cast(t.float()), 20)
    res[name] = {'ms': ms, 'ns_per_elem': ms * 1e6 / t.numel()}
out(1258, by_tensor=res)
out(1241, small_vs_large_ns_per_elem={'bias_512': res['bias_512']['ns_per_elem'],
                                     'big_4096x4096': res['big_4096x4096']['ns_per_elem']})
# 1205: convert vs recompute (recompute = regenerate via a GEMM from smaller inputs)
res = {}
for sz in (256, 1024, 4096):
    T = torch.tensor(rng.standard_normal((sz, sz)), dtype=torch.float32, device=dev)
    X = torch.tensor(rng.standard_normal((sz, sz // 4)), dtype=torch.float32, device=dev)
    Wm = torch.tensor(rng.standard_normal((sz // 4, sz)), dtype=torch.float32, device=dev)
    t_conv = bench(lambda: cast(T), 20)
    t_recomp = bench(lambda: cast(X @ Wm), 20)
    res[str(sz)] = {'convert_ms': t_conv, 'recompute_ms': t_recomp}
out(1205, by_size=res)
# 1218: layout effect on conversion cost
A = torch.tensor(rng.standard_normal((2048, 2048)), dtype=torch.float32, device=dev)
At = A.t()
As = A[::2]
res = {'contiguous': bench(lambda: cast(A), 20),
       'transposed_view': bench(lambda: cast(At), 20),
       'strided_rows': bench(lambda: cast(As), 20),
       'transposed_contiguous': bench(lambda: cast(At.contiguous()), 20)}
out(1218, **res)
# 1273: eager (convert once, reuse k times in fp8 GEMM) vs lazy (convert per use)
W = torch.tensor(rng.standard_normal((1024, 1024)), dtype=torch.float32, device=dev)
X = torch.tensor(rng.standard_normal((256, 1024)), dtype=torch.float32, device=dev)
Wm = W.t().contiguous()
def gemm_fp8(Wq, sq):
    Xq, sx = cast(X), None
    sx = X.abs().max() / 448.0
    Xq = (X / sx).to(torch.float8_e4m3fn)
    return torch._scaled_mm(Xq, Wq.t(), scale_a=sx, scale_b=sq, out_dtype=torch.float32)
sq = W.abs().max() / 448.0
Wq = (Wm / sq).to(torch.float8_e4m3fn)
t_cast_W = bench(lambda: (Wm / sq).to(torch.float8_e4m3fn), 20)
t_gemm = bench(lambda: gemm_fp8(Wq, sq), 20)
res = {}
for k in (1, 2, 4, 8):
    eager = t_cast_W + k * t_gemm
    lazy = k * (t_cast_W + t_gemm)
    res[str(k)] = {'eager_ms': eager, 'lazy_ms': lazy}
out(1273, by_reuse=res, cast_once_ms=t_cast_W, gemm_ms=t_gemm)
# 1277: convert before vs after a transpose (memory op)
res = {'convert_then_transpose': bench(lambda: cast(A).t(), 20),
       'transpose_then_convert': bench(lambda: cast(At), 20),
       'convert_only': bench(lambda: cast(A), 20),
       'transpose_only_bf16': bench(lambda: A.to(torch.bfloat16).t().contiguous(), 20)}
out(1277, **res)
json.dump(RES, open(f'{OUT}/conv_gpu1.json', 'w'), default=float)
print('ALL DONE', flush=True)
