#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""A1 fetch 3 (micro): Qwen4 full-attention role = its KV-cache tensors (layers
3,7,...,39). #59 exact shares + #62 clamped ranking on cache_k + cache_v pools."""
import math, re, struct, time
import numpy as np
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')

def build_table(ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(128):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee':
                continue
            if m == (1 << mbits) - 1:
                continue
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        elif e == 0:
            v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else:
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v); codes.append(c)
    return np.array(vals), np.array(codes, dtype=np.uint8)

class BulkFP8:
    def __init__(self, name, ebits, mbits, bias, specials):
        self.name, self.mbits, self.specials = name, mbits, specials
        self.vals, self.codes = build_table(ebits, mbits, bias, specials)
        self.max_finite = self.vals[-1]
        self.top_step = self.vals[-1] - self.vals[-2]
        self.top_mid = self.vals[-1] + self.top_step / 2
        self.inf_code = ((1 << ebits) - 1) << mbits
    def quantize_mag(self, x):
        v, c = self.vals, self.codes
        idx = np.searchsorted(v, x, side='left')
        idx_c = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idx_c] == x)
        hi_i = np.minimum(idx, len(v) - 1); lo_i = np.maximum(idx - 1, 0)
        d_lo = x - v[lo_i]; d_hi = v[hi_i] - x
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & (((c[lo_i] & ((1 << self.mbits) - 1)) % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        codes = np.where(exact, c[idx_c], c[pick]).copy(); deq = np.where(exact, v[idx_c], v[pick]).copy()
        kind = np.zeros(x.shape, dtype=np.uint8)
        over = x > self.max_finite
        if np.any(over):
            xo = x[over]
            if self.specials == 'ieee':
                is_inf = xo > self.top_mid
                codes[over] = np.where(is_inf, self.inf_code, int(c[-1])).astype(np.uint8)
                deq[over] = np.where(is_inf, np.inf, self.max_finite)
                kind[over] = is_inf.astype(np.uint8)
            else:
                codes[over] = int(c[-1]); deq[over] = self.max_finite
        return codes, deq, kind
    def quantize(self, x):
        sign = (x < 0) | ((x == 0) & np.signbit(x))
        codes, deq, kind = self.quantize_mag(np.abs(x))
        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)
        deq = np.where(sign, -deq, deq)
        codes = np.where(x == 0, 0, codes); deq = np.where(x == 0, 0.0, deq)
        return codes, deq, kind

E4M3FN = BulkFP8('E4M3FN', 4, 3, 7, 'fn')
E5M2 = BulkFP8('E5M2', 5, 2, 15, 'ieee')
SPLITS = {nm: BulkFP8(nm, e, m, b, 'ieee') for nm, e, m, b in
          [('E1M6', 1, 6, 0), ('E2M5', 2, 5, 1), ('E3M4', 3, 4, 3),
           ('E4M3S', 4, 3, 7), ('E5M2S', 5, 2, 15), ('E6M1', 6, 1, 31)]}
SPLITS['E4M3FN'] = E4M3FN
CANDS = list(SPLITS.values())

def grade(fmt, x):
    xf = np.asarray(x, dtype=np.float64)
    codes, deq, kind = fmt.quantize(xf)
    err = deq - xf
    finite = kind == 0
    denom = float((xf ** 2).sum())
    rel = math.sqrt(float((err[finite] ** 2).sum()) / denom) if denom > 0 else 0.0
    deqc = np.where(finite, deq, np.sign(xf) * fmt.max_finite)
    relc = math.sqrt(float(((deqc - xf) ** 2).sum()) / denom) if denom > 0 else 0.0
    return rel, float((~finite).mean()), relc, float((err == 0).mean())

entries = {}
with open(f'{OUT}/act_qwen4.bin', 'rb') as f:
    n = struct.unpack('<I', f.read(4))[0]
    for _ in range(n):
        nl = struct.unpack('<H', f.read(2))[0]
        name = f.read(nl).decode()
        f.read(16)
        nr = struct.unpack('<I', f.read(4))[0]
        arr = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
        if re.match(r'^cache_[kv]_l\d+', name):
            entries[name] = arr
hb(f'cache entries {len(entries)}')
K = np.concatenate([a for n, a in entries.items() if n.startswith('cache_k')])
V = np.concatenate([a for n, a in entries.items() if n.startswith('cache_v')])
P = np.concatenate([K, V])
print(f'cache pools: K {K.size:,} V {V.size:,}; ranges K [{K.min():.3g},{K.max():.3g}] V [{V.min():.3g},{V.max():.3g}]', flush=True)
print(f'F3 #59 QW/attn_full(KV cache): n={P.size:,} exact e5m2 {grade(E5M2, P)[3]:.3%} e4m3fn {grade(E4M3FN, P)[3]:.3%}', flush=True)
scored = sorted(((grade(f, P)[2], f.name, grade(f, P)[1], grade(f, P)[0]) for f in CANDS))
print('F3 #62 QW/attn_full role: ' + '; '.join(f'{n_} cl {rc:.5f} (fin {rf:.5f}, ovf {o:.3%})' for rc, n_, o, rf in scored[:3]), flush=True)
hb('DONE')
