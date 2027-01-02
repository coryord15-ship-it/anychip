#!/usr/bin/env python3
"""WHY phase W36 — stage-by-stage NaN trace through the CPU emulation lane.
Lane under test: harness/fp8bulk.py (BulkFP8.quantize) + the q8() wrapper
pattern from jobs/emul_vm1.py (the #1884 construction). Reference:
harness/fp8ref.py. Native-lane record: LANE #1725 (torch GPU cast of NaN ->
NaN code 0x7F in e4m3fn, confined to its row in GEMM).
Writes why_w36_results.json beside this file; prints progress."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E4M3STD_B, E5M2_B
from fractions import Fraction

OUT = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/why_w36_results.json')
res = {}

def show(fmt, label, x):
    codes, deq, kind = fmt.quantize(np.array(x, dtype=np.float64))
    res.setdefault(fmt.name, {})[label] = {
        'in': [repr(v) for v in x],
        'codes': [f'0x{int(c):02X}' for c in codes],
        'deq': [repr(float(d)) for d in deq],
        'kind': [int(k) for k in kind]}
    print(fmt.name, label, res[fmt.name][label], flush=True)

probe = [np.nan, -np.nan, np.inf, -np.inf, 1.0, -1.0, 500.0, 0.0]
for f in (E4M3FN_B, E4M3STD_B, E5M2_B):
    show(f, 'specials', probe)

# --- stage isolation inside quantize_mag for a single NaN (E4M3FN) ---
f = E4M3FN_B
x = np.array([np.nan])
v = f.vals
idx = np.searchsorted(v, x, side='left')
res['stage_trace'] = {
    'searchsorted_idx_for_nan': int(idx[0]), 'table_len': int(len(v)),
    'over_test_nan_gt_maxfinite': bool((x > f.max_finite)[0]),
    'd_lo_is_nan': bool(np.isnan(x - v[min(int(idx[0]), len(v)-1)])),
    'choose_hi_for_nan': bool((v[min(int(idx[0]), len(v)-1)] - x) < (x - v[max(int(idx[0])-1, 0)])),
    'sign_for_nan': bool((x < 0) | ((x == 0) & np.signbit(x))),
    'sign_for_neg_nan': bool((np.array([-np.nan]) < 0) | ((np.array([-np.nan]) == 0) & np.signbit(np.array([-np.nan])))),
}
print('stage_trace', res['stage_trace'], flush=True)

# --- fp8ref domain check: can the exact reference even take a NaN? ---
try:
    Fraction(float('nan'))
    res['fp8ref_nan'] = 'Fraction(nan) accepted (unexpected)'
except Exception as e:
    res['fp8ref_nan'] = f'Fraction(nan) raises {type(e).__name__}: reference domain is finite rationals only'
print('fp8ref_nan', res['fp8ref_nan'], flush=True)

# --- q8 wrapper (emul_vm1.py verbatim pattern): scale stage + full GEMM ---
def q8(x, f=E4M3FN_B, s=None):
    if s is None:
        a = np.abs(x).max(); s = a / f.max_finite if a > 0 else 1.0
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s

t = np.array([np.nan, 1.0, 2.0])
a = np.abs(t).max()
res['q8_scale_stage'] = {'amax_of_nan_tensor': repr(float(a)),
                         'amax_gt_0': bool(a > 0), 'scale_used': 1.0,
                         'q8_out': [repr(float(v)) for v in q8(t)]}
print('q8_scale_stage', res['q8_scale_stage'], flush=True)

rng = np.random.default_rng(7)
A = rng.standard_normal((8, 16)); B = rng.standard_normal((16, 8))
A[3, 5] = np.nan
emu = q8(A) @ q8(B)
res['q8_gemm'] = {'nan_positions_in_emulated_output': int(np.isnan(emu).sum()),
                  'row3_all_finite': bool(np.isfinite(emu[3]).all()),
                  'row3_max_abs': float(np.abs(emu[3]).max())}
print('q8_gemm', res['q8_gemm'], flush=True)

# --- avoidability: isnan pre-check patch sketch, verified ---
def quantize_nan_safe(fmt, x):
    codes, deq, kind = fmt.quantize(x)
    nan_mask = np.isnan(x)
    if np.any(nan_mask):
        nan_code = 0x7F if fmt.specials == 'fn' else (fmt.inf_code | ((1 << fmt.mbits) - 1))
        codes = np.where(nan_mask, nan_code, codes)
        deq = np.where(nan_mask, np.nan, deq)
        kind = np.where(nan_mask, 2, kind)
    return codes, deq, kind

c2, d2, k2 = quantize_nan_safe(E4M3FN_B, np.array([np.nan, 1.0]))
res['patch_check'] = {'codes': [f'0x{int(c):02X}' for c in c2],
                      'deq': [repr(float(d)) for d in d2], 'kind': [int(k) for k in k2]}
print('patch_check', res['patch_check'], flush=True)

json.dump(res, open(OUT, 'w'), indent=1, default=str)
print('WROTE', OUT, flush=True)
