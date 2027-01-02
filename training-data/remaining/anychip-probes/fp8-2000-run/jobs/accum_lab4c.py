#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 5, accum_lab4c: #338 third design. Lab4b's per-step
self-scaled requantisation of a scalar running sum is a no-op (a scalar scaled
by its own amax lands exactly on the top code), so survival weights came back
1.0 everywhere - an artefact, caught and disclosed. This rerun accumulates
the attention-denominator stream two realistic ways:
 (a) bf16 running sum (grid follows the sum's magnitude);
 (b) e4m3 running sum with a DELAYED scale fixed at the true total / 448
     (the scale a delayed-scaling pipeline would carry; partials fit, the
     grid is fixed for the whole stream).
Survival weight of term i: (S with term i doubled - S) / t_i, computed for
every i. 1.0 = the token contributes exactly its true weight."""
import json, time
import numpy as np

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/accum_lab4c.json'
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
        deq = np.where(ax > self.max_finite, self.max_finite, deq)
        deq = np.where(x < 0, -deq, deq)
        deq = np.where(x == 0, 0.0, deq)
        return deq

E4M3 = Fmt('e4m3fn', 8, 4, 3, 7, 'fn')
MF = E4M3.max_finite

def to_bf16_scalar(x):
    u = np.float32(x).view(np.uint32)
    r = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return float(np.uint32(r).view(np.float32))

rng = np.random.default_rng(338)
ctx = 512
q = rng.standard_normal(128)
Kk = rng.standard_normal((ctx, 128))
sc_all = Kk @ q / np.sqrt(128)
terms = np.exp(sc_all - sc_all.max())
total = float(terms.sum())
s_delayed = total / MF

def run_bf16(tv):
    acc = 0.0
    for t in tv:
        acc = to_bf16_scalar(acc + t)
    return acc

def run_e4m3_delayed(tv):
    acc = 0.0
    for t in tv:
        acc = float(np.clip(E4M3.q(np.array([(acc + t) / s_delayed]))[0] * s_delayed,
                            -MF * s_delayed, MF * s_delayed))
    return acc

for name, fn in [('bf16', run_bf16), ('e4m3_delayed_scale', run_e4m3_delayed)]:
    base = fn(terms)
    W = np.zeros(ctx)
    for i in range(ctx):
        t2 = terms.copy(); t2[i] *= 2.0
        W[i] = (fn(t2) - base) / terms[i]
    R[name] = {'final_sum': base, 'true_sum': total,
               'mean_survival_first_quarter': float(W[:ctx // 4].mean()),
               'mean_survival_middle': float(W[ctx // 4:-ctx // 4].mean()),
               'mean_survival_last_quarter': float(W[-ctx // 4:].mean()),
               'survival_min': float(W.min()), 'survival_max': float(W.max()),
               'share_of_terms_fully_absorbed': float((W == 0).mean())}
    prog(f'#338 {name} done')
R['note'] = 'lab4b self-scaled design was a no-op artefact (weights 1.0); this rerun uses bf16 and delayed-scale e4m3 accumulators'
prog('ACCUM LAB4C DONE')
