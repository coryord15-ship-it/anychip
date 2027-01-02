import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""CALIB #1066 repaired: staleness per tensor CLASS (the first run pooled all
classes into one amax, which is a construction artifact). fp8bulk embedded."""
import json, math, os, re, struct
import numpy as np
"""Vectorised numpy FP8 quantiser mirroring harness/fp8ref.py semantics exactly.
Build a magnitude table (values as float64 - all FP8 values are exactly
representable in float64) and quantise with RNE + fp8ref's top-of-range rules."""
import numpy as np

def build_table(ebits, mbits, bias, specials):
    """Returns (vals float64[K], codes uint8[K]) ascending magnitudes, sign bit 0."""
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(128):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee':
                continue  # inf/nan not in magnitude table
            else:
                if m == (1 << mbits) - 1:
                    continue  # fn nan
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
        self.top_mantissa = int(self.codes[-1]) & ((1 << mbits) - 1)
        self.inf_code = ((1 << ebits) - 1) << mbits

    def quantize_mag(self, x):
        """x: float64 array >= 0. Returns (codes uint8 (sign0), dequant float64, kind uint8)
        kind: 0 finite, 1 inf (ieee overflow)."""
        v, c = self.vals, self.codes
        idx = np.searchsorted(v, x, side='left')
        idx_c = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idx_c] == x)
        # bracket for non-exact, non-overflow
        hi_i = np.minimum(idx, len(v) - 1)
        lo_i = np.maximum(idx - 1, 0)
        d_lo = x - v[lo_i]
        d_hi = v[hi_i] - x
        choose_hi = d_hi < d_lo
        tie = d_lo == d_hi
        lo_mantissa = (c[lo_i] & ((1 << self.mbits) - 1))
        choose_hi = choose_hi | (tie & ((lo_mantissa % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        codes = c[pick].copy()
        deq = v[pick].copy()
        kind = np.zeros(x.shape, dtype=np.uint8)
        # overflow region: x > max_finite handled by bracket vs top rule
        over = x > self.max_finite
        if np.any(over):
            xo = x[over]
            sat = xo < self.top_mid
            tie_top = xo == self.top_mid
            if self.specials == 'ieee':
                # below mid -> max finite; at mid -> max finite if top mantissa even else inf;
                # above mid -> inf
                # fp8ref semantics: a top-midpoint tie lands on max finite for BOTH
                # parities (its 'overflow-tie' kind still returns the max code);
                # only strictly-above-midpoint overflows to Inf.
                is_inf = xo > self.top_mid
                co = np.where(is_inf, self.inf_code, int(c[-1])).astype(np.uint8)
                do = np.where(is_inf, np.inf, self.max_finite)
                ko = is_inf.astype(np.uint8)
            else:
                co = np.full(xo.shape, int(c[-1]), dtype=np.uint8)
                do = np.full(xo.shape, self.max_finite)
                ko = np.zeros(xo.shape, dtype=np.uint8)
            codes[over] = co; deq[over] = do; kind[over] = ko
        codes = np.where(exact, c[idx_c], codes)
        deq = np.where(exact, v[idx_c], deq)
        return codes, deq, kind

    def quantize(self, x):
        """Signed float64 array -> (byte codes uint8, dequant float64, kind uint8)."""
        sign = (x < 0) | ((x == 0) & np.signbit(x))
        codes, deq, kind = self.quantize_mag(np.abs(x))
        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)
        deq = np.where(sign, -deq, deq)
        # negative zero input: fp8ref returns code 0 for x==0 regardless of sign
        codes = np.where(x == 0, 0, codes)
        deq = np.where(x == 0, 0.0, deq)
        return codes, deq, kind

E4M3FN_B = BulkFP8('E4M3FN', 4, 3, 7, 'fn')
E4M3STD_B = BulkFP8('E4M3-STD', 4, 3, 7, 'ieee')
E5M2_B = BulkFP8('E5M2', 5, 2, 15, 'ieee')

E4M3FN_B = E4M3FN_B
OUT = os.path.expanduser('~/fp8-2000-run-out')
def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            entries[name] = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
    return entries
def base_name(k):
    b = k.split('|')[0]
    return re.sub(r'\s*\((view|permuted|reshaped|transposed)\)\s*$', '', b)
def cast_err(x, s):
    xf = np.asarray(x, dtype=np.float64)
    _, dq, kind = E4M3FN_B.quantize(xf / s)
    deq = np.where(kind == 0, dq, np.sign(xf) * 448.0) * s
    d = float((xf ** 2).sum())
    return math.sqrt(float(((deq - xf) ** 2).sum()) / d) if d > 0 else 0.0
def amax_scale(x):
    v = np.abs(np.asarray(x, dtype=np.float64)); v = v[np.isfinite(v)]
    return v.max() / 448.0 if v.size else 1.0
QW = load_bin(f'{OUT}/act2_qwen4.bin')
def class_pool(E, stem, phase):
    vs = []
    for k, v in E.items():
        if k.endswith('|' + phase) and base_name(k).startswith(stem):
            vs.append(v.astype(np.float64))
    return np.concatenate(vs)[:300000] if vs else np.array([])
for stem in ('ffn_up', 'attn_out', 'norm'):
    p0 = class_pool(QW, stem, 'P')
    if p0.size < 10000: continue
    s0 = amax_scale(p0)
    row = {}
    for w in range(8):
        pw = class_pool(QW, stem, f'W{w}')
        if pw.size < 10000: continue
        row[f'W{w}'] = {'age0': round(cast_err(pw, s0), 4), 'own': round(cast_err(pw, amax_scale(pw)), 4)}
    print('RESULT 1066', stem, json.dumps(row), flush=True)
print('DONE', flush=True)
