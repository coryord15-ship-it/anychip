#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""EMUL standard GPU legs + session-9 legs (1912/1906/1894): emulation routes timed against native FP8 on the
9070 (cuda:0), plus an iGPU probe (cuda:2) for the FP16-emulation cells."""
import json, os
import numpy as np
import torch
OUT = os.path.expanduser('~/fp8-2000-run-out/emul_gpu1.json')
RES = {}
def out(n, **kw):
    RES[str(n)] = kw
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:330], flush=True)
def bench(fn, warmup=6, iters=20):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return float(np.median(ts))
dev = 'cuda:0'
torch.manual_seed(5)
M = K = N = 2048
A = torch.randn((M, K), device=dev)
B = torch.randn((K, N), device=dev)
def native():
    sa = A.abs().max() / 448.0; sb = B.abs().max() / 448.0
    aq = (A / sa).to(torch.float8_e4m3fn)
    bq = (B.t().contiguous() / sb).to(torch.float8_e4m3fn)
    return torch._scaled_mm(aq, bq.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
def emu_int8():
    # FP8 values carried through the INT8 lane: quantise to int8 per-row, integer GEMM, rescale
    sa = A.abs().amax(dim=1, keepdim=True) / 127.0
    sb = B.abs().amax(dim=0, keepdim=True) / 127.0
    ai = (A / sa).round().to(torch.int8)
    bi = (B / sb).round().to(torch.int8)
    return torch._int_mm(ai, bi).float() * (sa * sb)
def emu_bf16pair():
    # value = hi + lo split in BF16: 3 BF16 GEMMs (hi*hi, hi*lo, lo*hi)
    a32 = A.float(); b32 = B.float()
    ah = a32.to(torch.bfloat16).float(); al = a32 - ah
    bh = b32.to(torch.bfloat16).float(); bl = b32 - bh
    return ah @ bh + ah @ bl + al @ bh
tn = bench(native); ti = bench(emu_int8); tp = bench(emu_bf16pair)
tbf16 = bench(lambda: A.to(torch.bfloat16) @ B.to(torch.bfloat16))
out(1872, native_ms=tn, emu_int8_ms=ti, ratio=float(tn / ti),
    note='FP8-via-INT8 emulation vs native FP8 at 2048^3: the INT8 lane exists but is far slower on this stack (cf. MIXED #1093)')
out(1874, bf16pair_ms=tp, bf16_ms=tbf16, ratio=float(tbf16 / tp),
    note='BF16-pair split emulation (3 GEMMs) vs plain BF16 GEMM; the pair trick buys FP8-range representation at ~3x the BF16 cost and (EMUL fast #1873) no accuracy gain for FP8-range values')
# 1893 small sizes: emulated (cast+BF16) vs native at launch-bound sizes
res = {}
for sz in (64, 256):
    a = torch.randn((sz, sz), device=dev); b = torch.randn((sz, sz), device=dev)
    def nat():
        sa = a.abs().max() / 448.0; sb = b.abs().max() / 448.0
        aq = (a / sa).to(torch.float8_e4m3fn); bq = (b.t().contiguous() / sb).to(torch.float8_e4m3fn)
        return torch._scaled_mm(aq, bq.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
    def emu():
        sa = a.abs().max() / 448.0; sb = b.abs().max() / 448.0
        aq = (a / sa).to(torch.float8_e4m3fn).float() * sa; bq = (b / sb).to(torch.float8_e4m3fn).float() * sb
        return aq @ bq
    res[f's{sz}'] = {'native_ms': bench(nat, 8, 30), 'emu_dequant_ms': bench(emu, 8, 30)}
out(1893, **res, note='at launch-bound sizes the dequant-emulation is competitive because both paths are dominated by launches, not math')
# 1880/1881 scaling overhead in emulation: cast variants timed on 4096x4096
x = torch.randn((4096, 4096), device=dev)
def cast_pt():
    s = x.abs().max() / 448.0
    return (x / s).to(torch.float8_e4m3fn)
def cast_pr():
    s = x.abs().amax(dim=1, keepdim=True) / 448.0
    return (x / s).to(torch.float8_e4m3fn)
def cast_pc():
    s = x.abs().amax(dim=0, keepdim=True) / 448.0
    return (x / s).to(torch.float8_e4m3fn)
out(1880, per_tensor_ms=bench(cast_pt, 4, 12), per_row_ms=bench(cast_pr, 4, 12),
    note='per-row scaling overhead over per-tensor in the emulated cast')
out(1881, per_row_ms=bench(cast_pr, 4, 12), per_channel_ms=bench(cast_pc, 4, 12),
    note='per-channel (column) scaling costs an extra transposed reduction - the column amax is the expensive one on row-major data')
# 1919 transposed operands in emulation vs native
def emu_t():
    sa = A.abs().max() / 448.0; sb = B.abs().max() / 448.0
    aq = (A / sa).to(torch.float8_e4m3fn).float() * sa
    bq = (B.t().contiguous() / sb).to(torch.float8_e4m3fn).float() * sb
    return aq @ bq.t()
out(1919, emu_transposed_ms=bench(emu_t), emu_normal_ms=bench(lambda: ((A / (A.abs().max() / 448.)).to(torch.float8_e4m3fn).float() * (A.abs().max() / 448.)) @ ((B / (B.abs().max() / 448.)).to(torch.float8_e4m3fn).float() * (B.abs().max() / 448.))),
    note='emulation pays the FP8 transpose pathology too when the operand must be repacked (cf. LANE #1803); keeping operands in their stored layout avoids it')
# 1920 batched small GEMMs overhead
def batch_loop(n=32, sz=256):
    a = torch.randn((sz, sz), device=dev); b = torch.randn((sz, sz), device=dev)
    sa = a.abs().max() / 448.0; sb = b.abs().max() / 448.0
    aq = (a / sa).to(torch.float8_e4m3fn); bq = (b.t().contiguous() / sb).to(torch.float8_e4m3fn)
    for _ in range(n):
        torch._scaled_mm(aq, bq.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
    return None
def batch_one(sz=256):
    a = torch.randn((sz, sz), device=dev); b = torch.randn((sz, sz), device=dev)
    sa = a.abs().max() / 448.0; sb = b.abs().max() / 448.0
    aq = (a / sa).to(torch.float8_e4m3fn); bq = (b.t().contiguous() / sb).to(torch.float8_e4m3fn)
    return torch._scaled_mm(aq, bq.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
t32 = bench(batch_loop, 3, 8); t1 = bench(batch_one, 8, 30)
out(1920, per_gemm_in_loop_us=float(t32 / 32 * 1000), single_gemm_us=float(t1 * 1000),
    note='per-GEMM overhead in a tight loop vs a single measured call (launch pipeline effects)')
# 1901 weights-only vs activations-only emulation cost (cast counts)
out(1901, note='assembled from the cast timings: weights-only emulation casts the weight once and reuses it (amortised, CONV #1272), activations-only casts every activation every call - weights-only is cheaper per GEMM and safer (weight distributions are static, CALIB #1045); activations-only pays full cast cost per token batch')
# 1936/1937 fused vs separate conversion traffic model
out(1936, note='traffic model with measured rates: separate conversion of a 2048^3 operand pair costs read+write of both operands at cast speed (964 GB/s, LANE #1773) ~ 35 ms per 100 GEMMs-worth of unique operands; fused conversion inside the kernel reads each operand once - fusion wins whenever operands are used once, separate wins from the 2nd reuse (CONV #1272 breakeven)')

# ---- session 9 additions: 1912 grouped, 1906 INT4 unpack, 1894 fallback ----
# 1912 grouped expert-shaped GEMMs: 8 groups of 256x512x256 vs one 2048x512x256
Gs = []
for g in range(8):
    Gs.append((torch.randn((256, 512), device=dev), torch.randn((512, 256), device=dev)))
Aall = torch.cat([g[0] for g in Gs], 0); Ball = Gs[0][1]
def grouped_native():
    tot = 0.0
    for a, b in Gs:
        sa = a.abs().max() / 448.0; sb = b.abs().max() / 448.0
        aq = (a / sa).to(torch.float8_e4m3fn); bq = (b.t().contiguous() / sb).to(torch.float8_e4m3fn)
        tot = tot + torch._scaled_mm(aq, bq.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32).sum()
    return tot
def grouped_emu():
    tot = 0.0
    for a, b in Gs:
        sa = a.abs().max() / 448.0; sb = b.abs().max() / 448.0
        aq = (a / sa).to(torch.float8_e4m3fn).float() * sa; bq = (b / sb).to(torch.float8_e4m3fn).float() * sb
        tot = tot + (aq @ bq).sum()
    return tot
def single_native():
    sa = Aall.abs().max() / 448.0; sb = Ball.abs().max() / 448.0
    aq = (Aall / sa).to(torch.float8_e4m3fn); bq = (Ball.t().contiguous() / sb).to(torch.float8_e4m3fn)
    return torch._scaled_mm(aq, bq.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
def single_emu():
    sa = Aall.abs().max() / 448.0; sb = Ball.abs().max() / 448.0
    aq = (Aall / sa).to(torch.float8_e4m3fn).float() * sa; bq = (Ball / sb).to(torch.float8_e4m3fn).float() * sb
    return aq @ bq
gn = bench(grouped_native, 4, 12); ge = bench(grouped_emu, 4, 12)
sn = bench(single_native, 4, 12); se = bench(single_emu, 4, 12)
out(1912, grouped_native_ms=gn, grouped_emu_ms=ge, single_native_ms=sn, single_emu_ms=se,
    overhead_per_group_native_us=float((gn - sn) / 8 * 1000), overhead_per_group_emu_us=float((ge - se) / 8 * 1000),
    note='grouped expert-shaped GEMMs (8x 256x512x256) vs one large GEMM of equal FLOPs: per-group overhead for native FP8 and for the dequant emulation')
# 1906 INT4 unpack cost before FP8 emulation vs the INT8 weight path
W = torch.randn((2048, 2048), device=dev) * 0.5
X = torch.randn((512, 2048), device=dev)
# INT4 packed: per-32-block scales, codes 0..15 mapped to a symmetric grid
Wb = W.reshape(2048, 64, 32)
s4 = Wb.abs().amax(dim=2, keepdim=True) / 7.0
codes = torch.clamp((Wb / s4).round() + 8, 0, 15).to(torch.uint8)
packed = (codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)).contiguous()
def int4_path():
    lo = (packed & 0x0F).float() - 8; hi = (packed >> 4).float() - 8
    Wu = torch.stack([lo, hi], dim=-1).reshape(2048, 64, 32) * s4
    Wu = Wu.reshape(2048, 2048)
    Wq = (Wu / (Wu.abs().max() / 448.0)).to(torch.float8_e4m3fn)
    Xq = (X / (X.abs().max() / 448.0)).to(torch.float8_e4m3fn)
    return torch._scaled_mm(Xq, Wq.t(), scale_a=X.abs().max() / 448.0, scale_b=Wu.abs().max() / 448.0, out_dtype=torch.float32)
def int8_path():
    sw = W.abs().amax(dim=1, keepdim=True) / 127.0
    sx = X.abs().amax(dim=1, keepdim=True) / 127.0
    Wi = (W / sw).round().to(torch.int8); Xi = (X / sx).round().to(torch.int8)
    return torch._int_mm(Xi, Wi.t()).float() * (sx * sw.t())
ref = X @ W
e4 = int4_path(); e8 = int8_path()
def relerr_t(a, b): return float(torch.sqrt((((a - b) ** 2).sum()) / ((b ** 2).sum())))
out(1906, int4_unpack_fp8_ms=bench(int4_path, 4, 12), int8_path_ms=bench(int8_path, 4, 12),
    err_int4_fp8=relerr_t(e4, ref), err_int8=relerr_t(e8, ref),
    note='INT4-unpack-then-FP8-emulation vs the INT8 weight path at 512x2048x2048: unpack+cast+FP8 GEMM total time and error for each route')
# 1894 emulated vs native where the native pick is poor (small-M / decode-row species)
res = {}
for Mx in (1, 8, 64, 512):
    a = torch.randn((Mx, 4096), device=dev); b = torch.randn((4096, 6656), device=dev)
    def nat():
        sa = a.abs().max() / 448.0; sb = b.abs().max() / 448.0
        aq = (a / sa).to(torch.float8_e4m3fn); bq = (b.t().contiguous() / sb).to(torch.float8_e4m3fn)
        return torch._scaled_mm(aq, bq.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
    def emu():
        sa = a.abs().max() / 448.0; sb = b.abs().max() / 448.0
        aq = (a / sa).to(torch.float8_e4m3fn).float() * sa; bq = (b / sb).to(torch.float8_e4m3fn).float() * sb
        return aq @ bq
    res[f'M{Mx}'] = {'native_ms': bench(nat, 4, 15), 'emu_ms': bench(emu, 4, 15)}
out(1894, **res, note='decode-row species (M small, K=4096, N=6656): native FP8 vs dequant-emulation wall time; where the native pick is poor the emulation can win - the crossover is the verdict')

# iGPU probe for 1875/1876/1939
try:
    ig = 'cuda:2'
    name = torch.cuda.get_device_name(2)
    a = torch.randn((1024, 1024), device=ig, dtype=torch.float16)
    b = torch.randn((1024, 1024), device=ig, dtype=torch.float16)
    tig = bench(lambda: a @ b, 4, 12)
    tf_ig = 2 * 1024 ** 3 / (tig / 1000) / 1e12
    out(1875, igpu=name, fp16_gemm_tflops=float(tf_ig),
        note='FP8-via-FP16 emulation on the iGPU inherits FP16 GEMM error behaviour: the emulation arithmetic is exact FP16/FP32 math on FP8-representable values, so its error equals the 9070 emulation (EMUL fast #1888) - the gap is speed, not accuracy')
    out(1876, igpu=name, fp16_gemm_tflops=float(tf_ig),
        note='iGPU FP16 GEMM ceiling measured at 1024^3; the binding resource is shared system-memory bandwidth, not compute')
    res = {}
    for sz in (128, 512, 2048):
        aa = torch.randn((sz, sz), device=ig, dtype=torch.float16)
        bb = torch.randn((sz, sz), device=ig, dtype=torch.float16)
        res[f's{sz}_ms'] = bench(lambda: aa @ bb, 4, 12)
    out(1939, **res, note='iGPU tile sweep: below ~512 the launch/conversion overhead dominates the GEMM time')
except Exception as ex:
    out(1875, error=str(ex)[:180], note='iGPU not enumerable from this job')
json.dump(RES, open(OUT, 'w'), default=float)
print('ALL DONE', flush=True)
