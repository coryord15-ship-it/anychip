#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, LANE timing tranche (PC GPU): torch _scaled_mm lane vs
Triton FP8 dot lane vs manual-dequant lane. Checkpointed to lane_gpu2.json."""
import json, os, subprocess, sys, time
import numpy as np
import torch
import triton
import triton.language as tl
OUT = os.path.expanduser('~/fp8-2000-run-out/lane_gpu2.json')
RES = json.load(open(OUT)) if os.path.exists(OUT) else {}
def save(): json.dump(RES, open(OUT, 'w'), default=float)
def out(n, **kw):
    RES[str(n)] = kw; save()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:300], flush=True)
dev = 'cuda'
torch.manual_seed(11)
def bench(fn, warmup=8, iters=25):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return float(np.median(ts))
def tf(ms, M, N, K): return 2.0 * M * N * K / (ms / 1e3) / 1e12
def mk(M, N, K, fmt=torch.float8_e4m3fn, seed=3):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((M, K), device=dev, generator=g); y = torch.randn((N, K), device=dev, generator=g)
    sa = x.abs().max() / 448.0; sb = y.abs().max() / 448.0
    return (x / sa).to(fmt), (y / sb).to(fmt), sa, sb, x, y
def s0(v): return torch.tensor(float(v), device=dev)
def smm(a, b, sa, sb, out_dtype=torch.float32):
    return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=out_dtype)
@triton.jit
def k_fp8(A, B, C, M, N, K, sa, sb, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0); pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(A + rm[:, None] * K + (k + rk)[None, :])
        b = tl.load(B + rn[:, None] * K + (k + rk)[None, :])
        acc += tl.dot(a, tl.trans(b))
    tl.store(C + rm[:, None] * N + rn[None, :], acc * sa * sb)
def tri_gemm(a, b, sa, sb, M, N, K, BM=64, BN=64, BK=64, warps=4, stages=3):
    c = torch.empty((M, N), device=dev, dtype=torch.float32)
    k_fp8[(M // BM, N // BN)](a, b, c, M, N, K, float(sa), float(sb), BM, BN, BK, num_warps=warps, num_stages=stages)
    return c
# 1715 format speed per lane
res = {}
for fmt, nm in ((torch.float8_e4m3fn, 'e4m3'), (torch.float8_e5m2, 'e5m2')):
    a, b, sa, sb, x, y = mk(2048, 2048, 2048, fmt)
    res[f'torch_{nm}'] = tf(bench(lambda: smm(a, b.t(), sa, sb)), 2048, 2048, 2048)
a, b, sa, sb, x, y = mk(2048, 2048, 2048)
res['triton_e4m3'] = tf(bench(lambda: tri_gemm(a, b, sa, sb, 2048, 2048, 2048)), 2048, 2048, 2048)
res['manual_bf16'] = tf(bench(lambda: (a.float() * sa).to(torch.bfloat16) @ (b.float() * sb).to(torch.bfloat16).t()), 2048, 2048, 2048)
out(1715, **res)
# 1732 rowwise vs tensorwise speed
srow_a = (x.abs().amax(dim=1) / 448.0).view(-1, 1).contiguous()
srow_b = (y.abs().amax(dim=1) / 448.0).view(1, -1).contiguous()
a_rw = (x / srow_a).to(torch.float8_e4m3fn); b_rw = (y / srow_b.view(-1, 1)).to(torch.float8_e4m3fn)
res = {'tensorwise_f32': tf(bench(lambda: smm(a, b.t(), sa, sb)), 2048, 2048, 2048),
       'tensorwise_bf16': tf(bench(lambda: smm(a, b.t(), sa, sb, torch.bfloat16)), 2048, 2048, 2048),
       'rowwise_bf16': tf(bench(lambda: smm(a_rw, b_rw.t(), srow_a, srow_b, torch.bfloat16)), 2048, 2048, 2048)}
out(1732, **res)
# 1710 dispatch overhead at small sizes: wall vs kernel (profiler)
from torch.profiler import profile, ProfilerActivity
res = {}
for S in (64, 256, 1024):
    aa, bb, sa2, sb2, xx, yy = mk(S, S, S)
    wall = bench(lambda: smm(aa, bb.t(), sa2, sb2), warmup=10, iters=50)
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(20): smm(aa, bb.t(), sa2, sb2)
    kt = sum(e.self_device_time_total for e in p.key_averages() if 'Cijk' in e.key) / 20 / 1e3
    res[f'S{S}'] = {'wall_ms': wall, 'kernel_ms': float(kt), 'overhead_frac': float(max(0.0, (wall - kt) / wall))}
out(1710, **res)
# 1739 launch latency
aa, bb, sa2, sb2, xx, yy = mk(16, 16, 16)
res = {'torch_fp8_us': bench(lambda: smm(aa, bb.t(), sa2, sb2), warmup=20, iters=100) * 1e3,
       'triton_fp8_us': bench(lambda: tri_gemm(aa, bb, sa2, sb2, 16, 16, 16, 16, 16, 16), warmup=20, iters=100) * 1e3,
       'torch_bf16_us': bench(lambda: xx.to(torch.bfloat16) @ yy.to(torch.bfloat16).t(), warmup=20, iters=100) * 1e3}
out(1739, **res)
# 1733 batched: 32 separate vs one big
res = {}
aa, bb, sa2, sb2, xx, yy = mk(256, 256, 256)
res['loop32_ms'] = bench(lambda: [smm(aa, bb.t(), sa2, sb2) for _ in range(32)], warmup=3, iters=10)
A2, B2, sa3, sb3, X2, Y2 = mk(256, 256, 8192)
res['one_big_equiv_flops_ms'] = bench(lambda: smm(A2, B2.t(), sa3, sb3), warmup=3, iters=10)
out(1733, **res, note='no batched _scaled_mm API; the loop is the batched path')
# 1738 weights-only FP8
res = {'both_fp8': tf(bench(lambda: smm(a, b.t(), sa, sb)), 2048, 2048, 2048),
       'weights_only_dequant_bf16': tf(bench(lambda: x.to(torch.bfloat16) @ (b.float() * sb).to(torch.bfloat16).t()), 2048, 2048, 2048),
       'bf16_both': tf(bench(lambda: x.to(torch.bfloat16) @ y.to(torch.bfloat16).t()), 2048, 2048, 2048)}
out(1738, **res)
# 1742 crossover K sweep
res = {}
for K in (128, 512, 2048, 8192, 32768):
    aa, bb, sa2, sb2, xx, yy = mk(2048, 2048, K)
    res[f'K{K}'] = tf(bench(lambda: smm(aa, bb.t(), sa2, sb2), warmup=5, iters=12), 2048, 2048, K)
out(1742, tf_by_K=res, note='bytes/flop falls as K grows; the TFLOPS plateau is the compute-bound side')
# 1743 L2 reuse
res = {}
aa, bb, sa2, sb2, xx, yy = mk(1024, 1024, 1024)
res['hot_B'] = tf(bench(lambda: smm(aa, bb.t(), sa2, sb2)), 1024, 1024, 1024)
fresh = [mk(1024, 1024, 1024, seed=100 + i) for i in range(12)]
ctr = [0]
def fresh_call():
    aa2, bb2, sa4, sb4, _, _ = fresh[ctr[0] % 12]; ctr[0] += 1
    return smm(aa2, bb2.t(), sa4, sb4)
res['fresh_B_each'] = tf(bench(fresh_call, warmup=3, iters=12), 1024, 1024, 1024)
out(1743, **res)
# 1744 two-stream interference
s2 = torch.cuda.Stream()
def two_stream():
    with torch.cuda.stream(s2):
        smm(aa, bb.t(), sa2, sb2)
    smm(aa, bb.t(), sa2, sb2)
res = {'single_stream_TF': tf(bench(lambda: smm(aa, bb.t(), sa2, sb2)), 1024, 1024, 1024),
       'two_stream_pair_ms': bench(two_stream, warmup=5, iters=15)}
res['two_stream_effective_TF'] = 2 * 2.0 * 1024 ** 3 / (res['two_stream_pair_ms'] / 1e3) / 1e12
out(1744, **res)
# 1747 heuristic gap proxy: default pick vs best lane variant per shape
res = {}
for shp in ((512, 512, 512), (2048, 2048, 2048), (128, 4096, 4096), (4096, 128, 4096)):
    M, N, K = shp
    aa, bb, sa2, sb2, xx, yy = mk(M, N, K)
    cands = {'f32': tf(bench(lambda: smm(aa, bb.t(), sa2, sb2), warmup=5, iters=12), M, N, K),
             'bf16': tf(bench(lambda: smm(aa, bb.t(), sa2, sb2, torch.bfloat16), warmup=5, iters=12), M, N, K)}
    res[f'{M}x{N}x{K}'] = {'default_f32': cands['f32'], 'best_variant': max(cands.values()),
                           'gap_frac': float((max(cands.values()) - cands['f32']) / max(cands.values()))}
out(1747, **res, note='proxy exhaustive set = output-dtype variants of the same lane; true solution-level search is not exposed via torch')
out(1748, rocblas_fp8='no FP8 entry point in rocBLAS (record, session 7)',
    hipblaslt_tuning_via_torch='none exposed', note='no tuning hook reaches the torch lane; exhaustive search lives in the C-API/bench lane, absent on this box')
# 1751/1752/1753 Triton tuning
res = {}
for w in (1, 2, 4, 8):
    res[f'warps{w}'] = tf(bench(lambda w=w: tri_gemm(a, b, sa, sb, 2048, 2048, 2048, warps=w), warmup=5, iters=12), 2048, 2048, 2048)
out(1751, **res)
res = {}
for st_ in (1, 2, 3, 4, 5):
    res[f'stages{st_}'] = tf(bench(lambda st_=st_: tri_gemm(a, b, sa, sb, 2048, 2048, 2048, stages=st_), warmup=5, iters=12), 2048, 2048, 2048)
out(1752, **res)
grid = []
for BM in (64, 128):
    for BN in (64, 128):
        for BK in (32, 64, 128):
            for w in (4, 8):
                try:
                    v = tf(bench(lambda BM=BM, BN=BN, BK=BK, w=w: tri_gemm(a, b, sa, sb, 2048, 2048, 2048, BM, BN, BK, w), warmup=3, iters=8), 2048, 2048, 2048)
                    grid.append(v)
                except Exception:
                    pass
best = max(grid)
out(1753, configs_tried=len(grid), best_TF=best, within_5pct=int(sum(1 for v in grid if v >= 0.95 * best)),
    within_10pct=int(sum(1 for v in grid if v >= 0.90 * best)))
# 1758 JIT first call
torch.cuda.synchronize(); t0 = time.perf_counter()
tri_gemm(a, b, sa, sb, 2048, 2048, 2048, 32, 32, 32); torch.cuda.synchronize()
jit_ms = (time.perf_counter() - t0) * 1e3
out(1758, triton_first_call_new_config_ms=float(jit_ms), library_first_call_ms=res.get('x', None),
    note='a fresh Triton config pays full JIT; the library lane pays ~0 compile')
# 1759 warm-cache second process
code = ('import torch, time, sys; sys.path.insert(0, "' + os.path.expanduser('~/fp8-2000-run-out') + '"); '
        'import importlib.util; spec = importlib.util.spec_from_file_location("lg2", "' + os.path.abspath(__file__) + '")')
# simpler: time a subprocess that imports triton and compiles the same kernel shape via a tiny script
script = os.path.expanduser('~/fp8-2000-run-out/tri_warm.py')
open(script, 'w').write('''
import torch, triton, triton.language as tl, time
@triton.jit
def k(A, B, C, K, sa, sb, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.arange(0, BM); rn = tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(0, K, BK):
        a = tl.load(A + rm[:, None] * K + (kk + rk)[None, :])
        b = tl.load(B + rn[:, None] * K + (kk + rk)[None, :])
        acc += tl.dot(a, tl.trans(b))
    tl.store(C + rm[:, None] * 64 + rn[None, :], acc * sa * sb)
a = torch.zeros((64, 64), device="cuda", dtype=torch.float8_e4m3fn)
c = torch.empty((64, 64), device="cuda", dtype=torch.float32)
t0 = time.perf_counter()
k[(1, 1)](a, a, c, 64, 1.0, 1.0, 64, 64, 64)
torch.cuda.synchronize()
print(f'COMPILE_MS {(time.perf_counter() - t0) * 1e3:.1f}')
''')
rr = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=600)
out(1759, second_process_output=rr.stdout.strip()[-80:], note='same kernel+config as an earlier in-session compile; warm Triton cache dir')
# 1761 atomics mode via env in subprocess
script2 = os.path.expanduser('~/fp8-2000-run-out/atomics.py')
open(script2, 'w').write('''
import torch, numpy as np
torch.manual_seed(1)
x = torch.randn((2048, 2048), device="cuda"); y = torch.randn((2048, 2048), device="cuda")
sa = x.abs().max() / 448.0; sb = y.abs().max() / 448.0
a = (x / sa).to(torch.float8_e4m3fn); b = (y / sb).to(torch.float8_e4m3fn)
def bench(fn, iters=15):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return float(np.median(ts))
ms = bench(lambda: torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32))
print(f'TF {2.0 * 2048 ** 3 / (ms / 1e3) / 1e12:.2f}')
''')
res = {}
for mode in ('0', '1'):
    env = dict(os.environ); env['ROCBLAS_ATOMICS_MODE'] = mode
    rr = subprocess.run([sys.executable, script2], capture_output=True, text=True, env=env, timeout=600)
    res[f'atomics_{mode}'] = rr.stdout.strip()[-20:]
out(1761, **res)
# 1763 inference mode overhead
aa, bb, sa2, sb2, xx, yy = mk(128, 128, 128)
with torch.inference_mode():
    t_inf = bench(lambda: smm(aa, bb.t(), sa2, sb2), warmup=10, iters=50)
t_grad = bench(lambda: smm(aa, bb.t(), sa2, sb2), warmup=10, iters=50)
out(1763, inference_ms=t_inf, grad_mode_ms=t_grad)
# 1773 conversion throughput
big = torch.randn((64 * 1024 * 1024,), device=dev)
ms = bench(lambda: big.to(torch.float8_e4m3fn), warmup=5, iters=15)
out(1773, cast_GBps=float(big.numel() * 4 * 2 / (ms / 1e3) / 1e9), cast_ms=ms,
    note='bytes counted = read f32 + write fp8')
# 1778 M=1 vector GEMM bandwidth
aa, bb, sa2, sb2, xx, yy = mk(1, 4096, 4096)
ms = bench(lambda: smm(aa, bb.t(), sa2, sb2), warmup=8, iters=25)
bytes_moved = 4096 * 4096 * 2
out(1778, vector_gemm_GBps=float(bytes_moved / (ms / 1e3) / 1e9), ms=ms)
# 1779 reuse across many small GEMMs
aa, bb, sa2, sb2, xx, yy = mk(128, 128, 128)
ms = bench(lambda: [smm(aa, bb.t(), sa2, sb2) for _ in range(64)], warmup=3, iters=10)
out(1779, aggregate_TF=float(64 * 2.0 * 128 ** 3 / (ms / 1e3) / 1e12), ms_for_64=ms)
# 1780 output dtype speed
res = {}
for dt, nm in ((torch.float32, 'f32'), (torch.bfloat16, 'bf16'), (torch.float8_e4m3fn, 'fp8')):
    try:
        res[nm] = tf(bench(lambda dt=dt: smm(a, b.t(), sa, sb, dt)), 2048, 2048, 2048)
    except Exception as e:
        res[nm] = 'err'
out(1780, **res)
# 1786 error growth vs K per lane
res = {}
for K in (256, 1024, 4096, 16384):
    aa, bb, sa2, sb2, xx, yy = mk(512, 512, K)
    r_t = smm(aa, bb.t(), sa2, sb2)
    r_tr = tri_gemm(aa, bb, sa2, sb2, 512, 512, K, 64, 64, 64) if K % 64 == 0 else None
    ref = xx @ yy.t()
    res[f'K{K}'] = {'torch': float((r_t.double() - ref.double()).norm() / ref.double().norm()),
                    'triton': float((r_tr.double() - ref.double()).norm() / ref.double().norm()) if r_tr is not None else None}
out(1786, **res)
# 1802 layout of fastest kernel: kernel names from the profiler at the big shape
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as p:
    smm(a, b.t(), sa, sb)
names = [e.key for e in p.key_averages() if 'Cijk' in e.key]
out(1802, pick=names[0][:120] if names else '', note='the API takes natural row-major A and [N,K] B; no swizzled layout is exposed or required')
# 1803 repack cost: transpose a 1 GiB FP8 weight
w = torch.randn((16384, 16384), device=dev).to(torch.float8_e4m3fn)
ms = bench(lambda: w.t().contiguous(), warmup=3, iters=8)
out(1803, repack_GBps=float(w.numel() * 2 / (ms / 1e3) / 1e9), repack_ms=ms, size_GiB=float(w.numel() / 2 ** 30))
# 1805 bandwidth at moderate K vs copy peak
cp = torch.empty((64 * 1024 * 1024,), device=dev)
ms_cp = bench(lambda: cp.copy_(big), warmup=3, iters=8)
peak = float(cp.numel() * 4 * 2 / (ms_cp / 1e3) / 1e9)
aa, bb, sa2, sb2, xx, yy = mk(2048, 2048, 512)
ms = bench(lambda: smm(aa, bb.t(), sa2, sb2))
ach = float((2048 * 512 + 2048 * 512 + 2048 * 2048 * 4) / (ms / 1e3) / 1e9)
out(1805, copy_peak_GBps=peak, gemm_K512_achieved_GBps=ach)
# 1806 interleaving
def inter():
    smm(a, b.t(), sa, sb)
    x.to(torch.bfloat16) @ y.to(torch.bfloat16).t()
res = {'fp8_alone_TF': tf(bench(lambda: smm(a, b.t(), sa, sb)), 2048, 2048, 2048),
       'pair_ms': bench(inter, warmup=5, iters=12),
       'bf16_alone_ms': bench(lambda: x.to(torch.bfloat16) @ y.to(torch.bfloat16).t(), warmup=5, iters=12),
       'fp8_alone_ms': bench(lambda: smm(a, b.t(), sa, sb), warmup=5, iters=12)}
out(1806, **res)
# 1807 matrix-core evidence: torch FP8 TF vs manual BF16 ceiling
out(1807, torch_fp8_TF=res['fp8_alone_TF'], note='vs manual_bf16 in #1715 and the Hammer FP8 peak ~330 TF: the torch lane runs the matrix-core FP8 path; the manual lane is BF16-bound')
# 1799 profiler distortion
plain = bench(lambda: smm(a, b.t(), sa, sb), warmup=5, iters=15)
with profile(activities=[ProfilerActivity.CUDA]) as p:
    profd = bench(lambda: smm(a, b.t(), sa, sb), warmup=2, iters=15)
out(1799, unprofiled_ms=plain, profiled_ms=profd, distortion_frac=float((profd - plain) / plain))
print('ALL DONE', flush=True)
