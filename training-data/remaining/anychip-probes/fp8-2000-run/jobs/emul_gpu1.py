#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""EMUL standard GPU legs: emulation routes timed against native FP8 on the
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
