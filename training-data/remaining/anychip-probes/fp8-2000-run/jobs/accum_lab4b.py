#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 5, accum_lab4b: corrected reruns of three lab4 legs whose
first designs did not isolate their mechanisms.
- #297: lab4 used a dominating-score gap of 30 (small mass ~1e-10, below every
  accumulator's resolution identically) and divided the TRUE numerator by the
  accumulated denominator. Rerun: gap 12 (small mass ~1e-3), numerator and
  denominator both accumulated in the tested precision; lost mass = true
  small-probability mass minus computed small-probability mass.
- #298: lab4 stored exp outputs with per-row scales, which normalised away
  the overflow being tested. Rerun: exp computed and held in bf16 (the
  realistic low-precision path): without max subtraction, scores > ~88.7
  overflow bf16's range at the exp itself; counts of inf/nan terms and of
  underflowed-to-zero terms, with vs without max subtraction.
- #338: lab4 measured only end-point divergence, not recency. Rerun measures
  per-token survival weights: in an incremental e4m3-accumulated attention
  denominator stream, double term i and measure the change in the final sum;
  w_i = delta / t_i is token i's effective weight (1.0 = survived intact).
  Vectorised over all i simultaneously."""
import json, time
import numpy as np

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/accum_lab4b.json'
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
MF = E4M3.max_finite

def to_bf16(x):
    x = np.asarray(x, dtype=np.float64).astype(np.float32)
    u = x.view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000)
    return r.view(np.float32).astype(np.float64)

def rnd(x, prec):
    if prec == 'f64': return x
    if prec == 'f32': return np.asarray(x, dtype=np.float64).astype(np.float32).astype(np.float64)
    if prec == 'bf16': return to_bf16(x)
    if prec == 'e4m3': return E4M3.q(x)
    raise ValueError(prec)

def accum_serial_vec(P, prec):
    P = np.atleast_2d(P)
    acc = np.zeros(P.shape[0])
    for k in range(P.shape[1]):
        acc = rnd(acc + P[:, k], prec)
    return acc

rng = np.random.default_rng(297)

# ---------- #297 rerun ----------
sc = rng.standard_normal((64, 256)) * 2
sc[:, 0] = sc.max(axis=1) + 12.0  # dominating score, gap 12 -> small mass ~1e-3..1e-5
e = np.exp(sc - sc.max(axis=1, keepdims=True))
true_small = (e[:, 1:] / e.sum(axis=1, keepdims=True)).sum(axis=1)
rows = {}
for prec in ['f32', 'bf16', 'e4m3']:
    num_small = accum_serial_vec(e[:, 1:], prec)
    den = accum_serial_vec(e, prec)
    got_small = num_small / den
    rows[prec] = {'mean_small_mass_true': float(true_small.mean()),
                  'mean_small_mass_computed': float(got_small.mean()),
                  'mean_mass_lost': float(np.mean(true_small - got_small)),
                  'fraction_of_small_mass_lost': float(np.mean((true_small - got_small) / (true_small + 1e-30)))}
R['297'] = rows
prog('#297 rerun done')

# ---------- #298 rerun: exp in bf16 ----------
sc3 = rng.standard_normal((256, 512)) * 30 + 40  # scores spanning the bf16 exp overflow point (~88.7)
def exp_counts(use_max):
    s = sc3 - sc3.max(axis=1, keepdims=True) if use_max else sc3
    with np.errstate(over='ignore', invalid='ignore'):
        eb = np.exp(s).astype(np.float32)
        eb = (eb.view(np.uint32) & 0xFFFF0000).view(np.float32)  # hold in bf16
    return {'inf_terms': int((~np.isfinite(eb)).sum()),
            'zero_terms_from_underflow': int(((eb == 0) & (s > -745)).sum()),
            'total_terms': int(eb.size)}
R['298'] = {'without_max_subtraction': exp_counts(False), 'with_max_subtraction': exp_counts(True),
            'note': 'exp evaluated and held in bf16; scores ~ N(40, 30) so the unshifted exp crosses bf16 max (3.4e38) for scores > 88.7'}
prog('#298 rerun done')

# ---------- #338 rerun: per-token survival weights ----------
ctx = 512
q = rng.standard_normal(128)
Kk = rng.standard_normal((ctx, 128))
sc_all = Kk @ q / np.sqrt(128)
terms = np.exp(sc_all - sc_all.max())  # positive denominator terms, true weights sum-normalised later
# baseline incremental e4m3 accumulation (scale refreshed per step from running amax)
def incremental(terms_vec):
    acc = 0.0
    for i, tv in enumerate(terms_vec):
        acc = acc + tv
        if acc > 0:
            s = acc / MF if False else None
        # requantise running sum to e4m3 with its own current scale each step (as in lab4 #338 numerator)
        if acc != 0:
            sc_ = abs(acc) / MF
            acc = float(np.clip(E4M3.q(np.array([acc / sc_]))[0] * sc_, -MF * sc_, MF * sc_))
    return acc
base = incremental(terms)
W = np.zeros(ctx)
for i in range(ctx):
    t2 = terms.copy(); t2[i] *= 2.0
    W[i] = (incremental(t2) - base) / terms[i]
pos = np.arange(ctx)
early = float(W[:ctx // 4].mean()); late = float(W[-ctx // 4:].mean())
mid = float(W[ctx // 4:-ctx // 4].mean())
R['338'] = {'mean_survival_weight_first_quarter': early, 'mean_survival_weight_middle': mid,
            'mean_survival_weight_last_quarter': late,
            'survival_weight_min': float(W.min()), 'survival_weight_max': float(W.max()),
            'note': 'w_i = (S with term i doubled - S) / t_i under incremental e4m3 requantisation of the running sum; 1.0 = token contributes exactly its true weight'}
prog('#338 rerun done')

prog('ACCUM LAB4B DONE')
