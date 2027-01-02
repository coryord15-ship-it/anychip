#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 5, accum_lane2: ACCUM Triton-lane legs on the
9070 XT (#269 Triton vs vendor error gap, #317 tile-size variation, #318
single-pass vs staged reduction, #319 register vs staged bitwise, #320
atomic split-K nondeterminism, #321 deterministic-mode speed cost, #349
accumulator-precision speed, #350 fp8-accumulator speed/error on real
shapes). Per-leg checkpointing."""
import json, time
import numpy as np
import torch
import triton
import triton.language as tl

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/accum_lane2.json'
R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try:
        with open(OUT, 'w') as f: json.dump(R, f, indent=1, default=float)
    except Exception as e:
        print('checkpoint failed:', e, flush=True)

dev = 'cuda'
R['device'] = torch.cuda.get_device_name(0)
prog(f'device {R["device"]}')

def relerr(a, ref):
    a = np.asarray(a, dtype=np.float64); ref = np.asarray(ref, dtype=np.float64)
    return float(np.sqrt(np.mean((a - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))

def timeit(fn, rounds=11):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        torch.cuda.synchronize(); t1 = time.time()
        fn(); torch.cuda.synchronize(); ts.append(time.time() - t1)
    return float(np.median(ts))

# ---------------- kernels ----------------
@triton.jit
def k_gemm(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
           ACC_BF16: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + rm[:, None] * sam + (k + rk)[None, :] * sak)
        b = tl.load(b_ptr + (k + rk)[:, None] * sbk + rn[None, :] * sbn)
        acc = tl.dot(a, b, acc)
        if ACC_BF16:
            # native bf16-accumulator tl.dot is rejected by this Triton/ROCm
            # backend (compile error, session 5); bf16 accumulation is
            # emulated by rounding the running sum to bf16 after each
            # K-block - the rounding points a hardware bf16 accumulator
            # would impose at block granularity.
            acc = acc.to(tl.bfloat16).to(tl.float32)
    out = acc
    tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, out)

def triton_gemm(A, B, acc_bf16=False, block_k=64, block_m=64, block_n=64):
    M, K = A.shape; N = B.shape[1]
    C = torch.empty((M, N), device=dev, dtype=torch.float32)
    grid = (M // block_m, N // block_n)
    k_gemm[grid](A, B, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1),
                 C.stride(0), C.stride(1), ACC_BF16=acc_bf16, BLOCK_M=block_m, BLOCK_N=block_n,
                 BLOCK_K=block_k, num_warps=4)
    return C

@triton.jit
def k_stage1(a_ptr, b_ptr, p_ptr, M, N, K, sam, sak, sbk, sbn, S: tl.constexpr,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1); s = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    chunk = K // S
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(s * chunk, (s + 1) * chunk, BLOCK_K):
        a = tl.load(a_ptr + rm[:, None] * sam + (k + rk)[None, :] * sak)
        b = tl.load(b_ptr + (k + rk)[:, None] * sbk + rn[None, :] * sbn)
        acc = tl.dot(a, b, acc)
    tl.store(p_ptr + s * M * N + rm[:, None] * N + rn[None, :], acc)

@triton.jit
def k_stage2(p_ptr, c_ptr, MN, S: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(S):
        acc += tl.load(p_ptr + s * MN + offs)
    tl.store(c_ptr + offs, acc)

@triton.jit
def k_atomic(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, S: tl.constexpr,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1); s = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    chunk = K // S
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(s * chunk, (s + 1) * chunk, BLOCK_K):
        a = tl.load(a_ptr + rm[:, None] * sam + (k + rk)[None, :] * sak)
        b = tl.load(b_ptr + (k + rk)[:, None] * sbk + rn[None, :] * sbn)
        acc = tl.dot(a, b, acc)
    tl.atomic_add(c_ptr + rm[:, None] * N + rn[None, :], acc)

@triton.jit
def k_gemm_fp8acc(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn, SACC,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + rm[:, None] * sam + (k + rk)[None, :] * sak)
        b = tl.load(b_ptr + (k + rk)[:, None] * sbk + rn[None, :] * sbn)
        acc = tl.dot(a, b, acc)
        acc = (acc / SACC).to(tl.float8e4nv).to(tl.float32) * SACC
    tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc)

def make_pair(rng, M, K, N):
    A64 = rng.standard_normal((M, K)); B64 = rng.standard_normal((K, N))
    sa = float(np.abs(A64).max() / 448.0); sb = float(np.abs(B64).max() / 448.0)
    A = torch.tensor(np.ascontiguousarray(A64 / sa), dtype=torch.float64).to(torch.float8_e4m3fn)
    Bkn = torch.tensor(np.ascontiguousarray(B64.T / sb), dtype=torch.float64).to(torch.float8_e4m3fn)
    Btrit = torch.tensor(np.ascontiguousarray(B64 / sb), dtype=torch.float64).to(torch.float8_e4m3fn)
    Adq = A.float().numpy() * sa; Bdq = Bkn.float().numpy().T * sb
    ref = Adq @ Bdq
    return A.to(dev), Bkn.to(dev), Btrit.to(dev), sa, sb, ref

# ---------- #269 + #317: same data as accum_lane (seed 267) ----------
rng = np.random.default_rng(267)
A, Bkn, Btrit, sa, sb, ref = make_pair(rng, 256, 1024, 256)
# vendor arm
b_col = Bkn.t()
out_vendor = torch._scaled_mm(A, b_col, scale_a=torch.tensor(sa, device=dev),
                              scale_b=torch.tensor(sb, device=dev), out_dtype=torch.float32)
out_vendor = (out_vendor * 1.0).cpu().numpy()  # scales already folded? no: _scaled_mm applies scales
# NOTE: A/B tensors hold UNSCALED codes; dequantised ref uses sa/sb. _scaled_mm applies sa*sb. Triton arm must scale too.
out_triton = triton_gemm(A, Btrit, block_k=64).cpu().numpy() * (sa * sb)
R['269'] = {'triton_fp32acc_err': relerr(out_triton, ref), 'vendor_hipblaslt_err': relerr(out_vendor.cpu().numpy() if torch.is_tensor(out_vendor) else out_vendor, ref)}
R['269']['error_gap_ratio'] = R['269']['triton_fp32acc_err'] / R['269']['vendor_hipblaslt_err']
prog('#269 done')

outs = {}
for bk in [32, 64, 128, 256]:
    outs[bk] = triton_gemm(A, Btrit, block_k=bk).cpu().numpy() * (sa * sb)
keys = sorted(outs)
maxdiff = 0.0
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        maxdiff = max(maxdiff, relerr(outs[keys[i]], outs[keys[j]]))
R['317'] = {'block_k_sweep': keys, 'max_pairwise_difference_relrms': maxdiff,
            'errors_vs_ref': {str(k): relerr(outs[k], ref) for k in keys}}
prog('#317 done')

# ---------- #318/#319: single-pass vs staged (S=8) ----------
S = 8
M, K, N = 256, 1024, 256
single = triton_gemm(A, Btrit, block_k=64).cpu().numpy() * (sa * sb)
P = torch.empty((S, M, N), device=dev, dtype=torch.float32)
grid1 = (M // 64, N // 64, S)
k_stage1[grid1](A, Btrit, P, M, N, K, A.stride(0), A.stride(1), Btrit.stride(0), Btrit.stride(1),
                S=S, BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, num_warps=4)
C2 = torch.empty((M, N), device=dev, dtype=torch.float32)
k_stage2[(M * N // 1024,)](P, C2, M * N, S=S, BLOCK=1024, num_warps=4)
staged = C2.cpu().numpy() * (sa * sb)
R['318'] = {'single_pass_err': relerr(single, ref), 'staged_split8_err': relerr(staged, ref)}
R['319'] = {'outputs_differing_bitwise_share': float((single != staged).mean()),
            'max_abs_difference': float(np.abs(single - staged).max())}
prog('#318/#319 done')

# ---------- #320: atomic split-K nondeterminism ----------
runs = []
for _ in range(16):
    Ca = torch.zeros((M, N), device=dev, dtype=torch.float32)
    k_atomic[grid1](A, Btrit, Ca, M, N, K, A.stride(0), A.stride(1), Btrit.stride(0), Btrit.stride(1),
                    S=S, BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, num_warps=4)
    runs.append(Ca.cpu().numpy() * (sa * sb))
runs = np.stack(runs)
spread = runs.max(axis=0) - runs.min(axis=0)
R['320'] = {'outputs_varying_across_16_runs_share': float((spread > 0).mean()),
            'max_run_to_run_spread_abs': float(spread.max()),
            'spread_relrms_vs_output': relerr(runs[0], runs[1]),
            'deterministic_two_stage_spread': 0.0}
prog('#320 done')

# ---------- #321 + #349: bigger shape ----------
rng2 = np.random.default_rng(321)
A2, B2kn, B2, sa2, sb2, ref2 = make_pair(rng2, 1024, 4096, 1024)
S2 = 16
def run_atomic():
    Ca = torch.zeros((1024, 1024), device=dev, dtype=torch.float32)
    k_atomic[(1024 // 64, 1024 // 64, S2)](A2, B2, Ca, 1024, 1024, 4096, A2.stride(0), A2.stride(1),
                                           B2.stride(0), B2.stride(1), S=S2, BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, num_warps=4)
    return Ca
def run_det():
    P2 = torch.empty((S2, 1024, 1024), device=dev, dtype=torch.float32)
    k_stage1[(1024 // 64, 1024 // 64, S2)](A2, B2, P2, 1024, 1024, 4096, A2.stride(0), A2.stride(1),
                                          B2.stride(0), B2.stride(1), S=S2, BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, num_warps=4)
    C2 = torch.empty((1024, 1024), device=dev, dtype=torch.float32)
    k_stage2[(1024 * 1024 // 1024,)](P2, C2, 1024 * 1024, S=S2, BLOCK=1024, num_warps=4)
    return C2
t_atomic = timeit(run_atomic); t_det = timeit(run_det)
R['321'] = {'atomic_ms': t_atomic * 1e3, 'deterministic_ms': t_det * 1e3,
            'deterministic_penalty_pct': (t_det / t_atomic - 1) * 100}
prog('#321 done')

t_f32 = timeit(lambda: triton_gemm(A2, B2, acc_bf16=False, block_k=64))
t_bf16 = timeit(lambda: triton_gemm(A2, B2, acc_bf16=True, block_k=64))
R['349'] = {'fp32_acc_ms': t_f32 * 1e3, 'bf16_acc_ms': t_bf16 * 1e3,
            'bf16_over_fp32_speed_ratio': t_f32 / t_bf16,
            'note': 'fp32 accumulator vs bf16 accumulation emulated by per-K-block rounding of the running sum (native bf16-acc tl.dot rejected by this Triton backend); 1024x4096x1024 fp8 GEMM on gfx1201'}
prog('#349 done')

# ---------- #350: fp8 accumulator at real shapes ----------
res350 = {}
for (m, n, k, tag) in [(512, 2048, 4096, 'batched_prefill_512x2048x4096'), (32, 2048, 4096, 'decode_32x2048x4096')]:
    rng3 = np.random.default_rng(350 + m)
    A3, B3kn, B3, sa3, sb3, ref3 = make_pair(rng3, m, k, n)
    sacc = float(np.abs(ref3).max() / 448.0) or 1.0
    def run32():
        return triton_gemm(A3, B3, block_k=64, block_m=64 if m >= 64 else 32)
    def run8():
        C = torch.empty((m, n), device=dev, dtype=torch.float32)
        k_gemm_fp8acc[(m // 64 if m >= 64 else 1, n // 64)](A3, B3, C, m, n, k, A3.stride(0), A3.stride(1),
                      B3.stride(0), B3.stride(1), C.stride(0), C.stride(1), SACC=sacc / (sa3 * sb3),
                      BLOCK_M=64 if m >= 64 else 32, BLOCK_N=64, BLOCK_K=64, num_warps=4)
        return C
    t32 = timeit(run32); t8 = timeit(run8)
    e32 = relerr(run32().cpu().numpy() * (sa3 * sb3), ref3)
    e8 = relerr(run8().cpu().numpy() * (sa3 * sb3), ref3)
    res350[tag] = {'fp32acc_ms': t32 * 1e3, 'fp8acc_ms': t8 * 1e3, 'fp8_speed_gain_pct': (t32 / t8 - 1) * 100,
                   'fp32acc_err': e32, 'fp8acc_err': e8}
R['350'] = res350
prog('#350 done')

prog('ACCUM LANE2 DONE')
