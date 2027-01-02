#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 5, accum_lab6: ACCUM format-pair and FMA legs
(#315, #322, #323, #324, #325) - numpy simulations on the lab1-3 engine.
Per-leg checkpointing."""
import json, time
import numpy as np

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/accum_lab6.json'
R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try:
        with open(OUT, 'w') as f: json.dump(R, f, indent=1, default=float)
    except Exception as e:
        print('checkpoint failed:', e, flush=True)

def build_table(nbits, ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(1 << (nbits - 1)):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee': continue
            if m == (1 << mbits) - 1: continue
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        elif e == 0: v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else: v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v); codes.append(c)
    return np.array(vals), np.array(codes, dtype=np.int64)

class Fmt:
    def __init__(self, name, nbits, ebits, mbits, bias, specials):
        self.name, self.mbits, self.specials = name, mbits, specials
        self.vals, self.codes = build_table(nbits, ebits, mbits, bias, specials)
        self.max_finite = float(self.vals[-1])
        self.top_mid = float(self.vals[-1] + (self.vals[-1] - self.vals[-2]) / 2)
    def q(self, x):
        x = np.asarray(x, dtype=np.float64)
        ax = np.abs(x); v, c = self.vals, self.codes
        idx = np.searchsorted(v, ax)
        idxc = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idxc] == ax)
        hi_i = idxc; lo_i = np.maximum(idx - 1, 0)
        d_lo = ax - v[lo_i]; d_hi = v[hi_i] - ax
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & (((c[lo_i] & ((1 << self.mbits) - 1)) % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        pick = np.where(exact, idxc, pick)
        deq = v[pick].copy()
        over = ax > self.max_finite
        if over.any():
            if self.specials == 'ieee':
                deq = np.where(over & (ax > self.top_mid), np.inf, deq)
            else:
                deq = np.where(over, self.max_finite, deq)
        deq = np.where(x < 0, -deq, deq)
        deq = np.where(x == 0, 0.0, deq)
        return deq

E4M3 = Fmt('e4m3fn', 8, 4, 3, 7, 'fn')
E5M2 = Fmt('e5m2', 8, 5, 2, 15, 'ieee')

def to_bf16(x):
    x = np.asarray(x, dtype=np.float64).astype(np.float32)
    u = x.view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000)
    return r.view(np.float32).astype(np.float64)

def rnd(x, prec):
    if prec == 'f64': return x
    if prec == 'f32': return np.asarray(x, dtype=np.float64).astype(np.float32).astype(np.float64)
    if prec == 'f16':
        with np.errstate(over='ignore', invalid='ignore'):
            return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float64)
    if prec == 'bf16': return to_bf16(x)
    if prec == 'e4m3': return E4M3.q(x)
    if prec == 'e5m2': return E5M2.q(x)
    raise ValueError(prec)

def accum_serial(P, prec):
    P = np.atleast_2d(P)
    acc = np.zeros(P.shape[0])
    for k in range(P.shape[1]):
        acc = rnd(acc + P[:, k], prec)
    return acc

def relerr(a, ref):
    a = np.asarray(a, dtype=np.float64); ref = np.asarray(ref, dtype=np.float64)
    return float(np.sqrt(np.mean((a - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))

def quantise(x, fmt):
    s = np.abs(x).max(axis=1, keepdims=True) / fmt.max_finite
    s = np.where(s > 0, s, 1.0)
    return np.clip(fmt.q(x / s) * s, -fmt.max_finite * s, fmt.max_finite * s)

rng = np.random.default_rng(315)

# ---------- #315 FMA vs separate multiply-add ----------
a = rng.standard_normal((96, 4096)); b = rng.standard_normal((96, 4096))
sa = np.abs(a).max(axis=1, keepdims=True) / E4M3.max_finite
sb = np.abs(b).max(axis=1, keepdims=True) / E4M3.max_finite
aq = np.clip(E4M3.q(a / sa) * sa, -E4M3.max_finite * sa, E4M3.max_finite * sa)
bq = np.clip(E4M3.q(b / sb) * sb, -E4M3.max_finite * sb, E4M3.max_finite * sb)
ref = (aq * bq).sum(axis=1)
# FMA path: product exact, only the sum rounds (bf16)
acc = np.zeros(96)
for k in range(4096):
    acc = to_bf16(acc + aq[:, k] * bq[:, k])
e_fma = relerr(acc, ref)
# separate path: product rounded to bf16 first, then sum rounds (bf16)
acc2 = np.zeros(96)
for k in range(4096):
    acc2 = to_bf16(acc2 + to_bf16(aq[:, k] * bq[:, k]))
e_sep = relerr(acc2, ref)
R['315'] = {'fma_one_rounding_err': e_fma, 'separate_two_rounding_err': e_sep,
            'ratio_separate_over_fma': e_sep / e_fma}
prog('#315 done')

# ---------- #322 order dependence per format ----------
rows = {}
for fmt, nm in [(E4M3, 'e4m3'), (E5M2, 'e5m2')]:
    x = rng.standard_normal((64, 4096)); y = rng.standard_normal((64, 4096))
    P = quantise(x, fmt) * quantise(y, fmt)
    f = accum_serial(P, 'bf16'); r = accum_serial(P[:, ::-1], 'bf16')
    rows[nm] = {'forward_reverse_difference_relrms': relerr(f, r),
                'forward_err': relerr(f, P.sum(axis=1))}
R['322'] = rows
prog('#322 done')

# ---------- #323 bf16 accumulation of e5m2 vs e4m3 products ----------
rows = {}
for fmt, nm in [(E4M3, 'e4m3'), (E5M2, 'e5m2')]:
    x = rng.standard_normal((64, 4096)); y = rng.standard_normal((64, 4096))
    P = quantise(x, fmt) * quantise(y, fmt)
    rows[nm] = {'bf16_acc_err': relerr(accum_serial(P, 'bf16'), P.sum(axis=1)),
                'f32_acc_err': relerr(accum_serial(P, 'f32'), P.sum(axis=1))}
R['323'] = rows
prog('#323 done')

# ---------- #324 fp16 accumulation overflow point for e5m2 dots ----------
first_inf = None
for mag in [1.0, 4.0, 16.0, 64.0, 256.0, 1024.0]:
    x = rng.standard_normal((32, 1024)) * mag; y = rng.standard_normal((32, 1024))
    P = quantise(x, E5M2) * quantise(y, E5M2)
    got = accum_serial(P, 'f16')
    if not np.isfinite(got).all():
        first_inf = mag
        break
R['324'] = {'first_input_magnitude_with_fp16_acc_overflow': first_inf,
            'note': 'operand scale factor swept 1..1024 at K=1024, e5m2 storage; fp16 ceiling 65504'}
prog('#324 done')

# ---------- #325 mixed formats: accumulate in wider vs narrower ----------
x = rng.standard_normal((64, 4096)); y = rng.standard_normal((64, 4096))
P = quantise(x, E4M3) * quantise(y, E5M2)
ref = P.sum(axis=1)
R['325'] = {'accumulate_in_e5m2_wider_err': relerr(accum_serial(P, 'e5m2'), ref),
            'accumulate_in_e4m3_narrower_err': relerr(accum_serial(P, 'e4m3'), ref),
            'accumulate_in_bf16_err': relerr(accum_serial(P, 'bf16'), ref),
            'accumulate_in_f32_err': relerr(accum_serial(P, 'f32'), ref)}
prog('#325 done')

prog('ACCUM LAB6 DONE')
