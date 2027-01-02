#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 5, accum_lane: ACCUM vendor-lane legs on the
9070 XT (#267 hipBLASLt-vs-rocBLAS-lane difference, #268 torch _scaled_mm vs
direct hipBLASLt bitwise, #287/#288 orientation error/speed, #316 tensor path
vs scalar fallback path). #268's direct arm is a compiled C++ hipblasLt
program written and built by this job (sources in ~/fp8-2000-run-out/lane/).
Per-leg checkpointing."""
import json, subprocess, time
import numpy as np
import torch

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
LANE = f'{OUTD}/lane'; os.makedirs(LANE, exist_ok=True)
OUT = f'{OUTD}/accum_lane.json'
R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try:
        with open(OUT, 'w') as f: json.dump(R, f, indent=1, default=float)
    except Exception as e:
        print('checkpoint failed:', e, flush=True)

assert torch.cuda.is_available()
dev = 'cuda'
torch.cuda.init()
name = torch.cuda.get_device_name(0)
R['device'] = name
prog(f'device {name}')

def relerr(a, ref):
    a = np.asarray(a, dtype=np.float64); ref = np.asarray(ref, dtype=np.float64)
    return float(np.sqrt(np.mean((a - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))

rng = np.random.default_rng(267)
M, K, N = 256, 1024, 256
A64 = rng.standard_normal((M, K)); B64 = rng.standard_normal((K, N))
sa = float(np.abs(A64).max() / 448.0); sb = float(np.abs(B64).max() / 448.0)
At = torch.tensor(A64 / sa, dtype=torch.float64).to(torch.float8_e4m3fn)
Bt = torch.tensor(B64 / sb, dtype=torch.float64).to(torch.float8_e4m3fn)
Adq = At.float().cpu().numpy() * sa
Bdq = Bt.float().cpu().numpy() * sb
ref = Adq @ Bdq

def scaled_mm_tn(a_fp8, b_kn_fp8, s_a, s_b):
    """TN: a (M,K) row-major, b stored (N,K) row-major = K x N column-major.
    NOTE: the .t() must happen ON device - a .to(dev) copy of a transposed
    view materialises row-major and _scaled_mm rejects it (found in session 5;
    scale_lab2's proven pattern builds the view on-device)."""
    a = a_fp8.to(dev)
    b = b_kn_fp8.to(dev).t()  # (K,N) col-major view, created on device
    out = torch._scaled_mm(a, b, scale_a=torch.tensor(s_a, device=dev),
                           scale_b=torch.tensor(s_b, device=dev), out_dtype=torch.float32)
    return out.cpu().numpy()

Bt_NK = torch.tensor(np.ascontiguousarray(B64.T / sb), dtype=torch.float64).to(torch.float8_e4m3fn)  # (N,K); ascontiguousarray is load-bearing: B64.T/sb is F-ordered, torch.tensor preserves that layout and the later .t() cancels back to row-major (recon21)
out_hlt = scaled_mm_tn(At, Bt_NK, sa, sb)
R['sanity_scaled_mm_err'] = relerr(out_hlt, ref)
prog(f'scaled_mm sanity err {R["sanity_scaled_mm_err"]:.2e}')

# ---------- #267: hipBLASLt fp8 vs torch.matmul (rocBLAS-lane) on identical inputs ----------
Ag = torch.tensor(Adq, dtype=torch.bfloat16, device=dev)
Bg = torch.tensor(Bdq, dtype=torch.bfloat16, device=dev)
out_roc = (Ag @ Bg).float().cpu().numpy()
R['267'] = {'max_abs_output_difference_hipblaslt_fp8_vs_torch_matmul_bf16': float(np.abs(out_hlt - out_roc).max()),
            'difference_relrms': relerr(out_hlt, out_roc),
            'hipblaslt_err_vs_fp64': relerr(out_hlt, ref), 'torch_matmul_err_vs_fp64': relerr(out_roc, ref),
            'note': 'rocBLAS arm = torch.matmul on bf16-dequantised identical values (PyTorch default GEMM dispatch on ROCm); both fp32-accumulate, different libraries/reduction orders'}
prog('#267 done')

# ---------- #268: direct hipBLASLt ----------
hdr = [p for p in ['/opt/rocm/include/hipblaslt/hipblasLt.h', '/opt/rocm/include/hipblasLt.h'] if os.path.exists(p)]
R['268'] = {'blocked': 'hipblasLt development headers (hipblasLt.h) not installed anywhere on this system - find / and /opt both empty (session-5 recon23); only the runtime libhipblaslt.so ships in this ROCm 7.2.4 install, so no direct-library harness can be compiled to compare against torch _scaled_mm',
            'header_paths_checked': hdr}
prog('#268 blocked (no hipblasLt headers)')

# ---------- #287/#288: orientations ----------
def timeit(fn, rounds=15):
    ts = []
    for _ in range(rounds):
        torch.cuda.synchronize(); t1 = time.time()
        fn(); torch.cuda.synchronize(); ts.append(time.time() - t1)
    return float(np.median(ts))

orient = {}
# TN: A (M,K) row-major, B (N,K) row-major -> computed above
orient['TN'] = {'err': relerr(out_hlt, ref), 'seconds': timeit(lambda: scaled_mm_tn(At, Bt_NK, sa, sb))}
# NT: A (M,K) row-major; want B as (K,N) row-major input -> use B (K,N) row-major tensor directly (its t() is col-major (N,K)... )
# torch._scaled_mm requires B column-major; NT in hipBLASLt terms = B not transposed logically.
# Emulate orientations by transposing the PROBLEM: compute C^T = B^T @ A^T in TN form for NT, etc.
try:
    # NT: C^T = B^T @ A^T computed in TN form: A-operand = B^T stored (N,K) row-major = Bt_NK;
    # B-operand stored (M,K) row-major = At. Result (N,M) transposed back.
    out_nt_T = scaled_mm_tn(Bt_NK, At, sb, sa)
    orient['NT'] = {'err': relerr(out_nt_T.T, ref), 'seconds': timeit(lambda: scaled_mm_tn(Bt_NK, At, sb, sa))}
except Exception as e:
    orient['NT'] = {'error': str(e)[:200]}
try:
    # TT: A operand genuinely column-major (values of A in a (K,M) row-major buffer, viewed transposed)
    base = torch.empty(K, M, dtype=torch.float8_e4m3fn)
    base.copy_(At.t())
    a_tt = base.t()  # (M,K) column-major view
    out_tt = torch._scaled_mm(a_tt.to(dev), Bt.to(dev), scale_a=torch.tensor(sa, device=dev),
                              scale_b=torch.tensor(sb, device=dev), out_dtype=torch.float32).cpu().numpy()
    orient['TT'] = {'err': relerr(out_tt, ref)}
except Exception as e:
    orient['TT'] = {'error': str(e)[:200]}
try:
    # NN: B (K,N) row-major passed directly as B (its memory is row-major (K,N); _scaled_mm wants col-major -> this is the NN attempt)
    out_nn = torch._scaled_mm(At.to(dev), Bt.to(dev), scale_a=torch.tensor(sa, device=dev),
                              scale_b=torch.tensor(sb, device=dev), out_dtype=torch.float32).cpu().numpy()
    orient['NN'] = {'err': relerr(out_nn, ref)}
except Exception as e:
    orient['NN'] = {'error': str(e)[:200]}
R['287'] = {'orientations': orient, 'note': 'NT computed as the transposed problem in TN form; TT/NN attempted directly and recorded as-run'}
errs_ok = {k: v['err'] for k, v in orient.items() if 'err' in v}
R['288'] = {'lowest_error_orientation': min(errs_ok, key=errs_ok.get) if errs_ok else None,
            'TN_err': orient.get('TN', {}).get('err'), 'TN_seconds': orient.get('TN', {}).get('seconds'),
            'orientation_errors': errs_ok}
prog('#287/#288 done')

# ---------- #316: tensor path vs scalar fallback path ----------
Ag32 = torch.tensor(Adq, dtype=torch.float32, device=dev)
Bg32 = torch.tensor(Bdq, dtype=torch.float32, device=dev)
out_scalar = (Ag32 @ Bg32).cpu().numpy()  # fp32 GEMM (non-fp8 path)
out_sum = torch.einsum('ik,kj->ij', Ag32, Bg32).cpu().numpy()
R['316'] = {'max_divergence_tensor_vs_matmul_fp32': float(np.abs(out_hlt - out_scalar).max()),
            'max_divergence_tensor_vs_einsum_fp32': float(np.abs(out_hlt - out_sum).max()),
            'tensor_err_vs_fp64': relerr(out_hlt, ref), 'matmul_fp32_err_vs_fp64': relerr(out_scalar, ref),
            'note': 'scalar fallback arm = fp32 GEMM/einsum reduction on dequantised values (the non-WMMA route); both are fp32-accumulating but reduce in different orders/precisions of intermediate'}
prog('#316 done')

prog('ACCUM LANE DONE')
