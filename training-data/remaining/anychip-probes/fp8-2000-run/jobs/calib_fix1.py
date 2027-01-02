#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""Session 8 CALIB repairs: 1058 (3-chunk split), 1059 (nanmedian), 1077 (all-layer
curves), 1082 (phase-stripped keys). Also prints 1041/1042 from calib_pc1.json."""
import json, math, os, re, struct
import numpy as np
# ---- fp8bulk verbatim copy ----
# ---- fp8bulk verbatim copy ----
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
R1 = json.load(open(f'{OUT}/calib_pc1.json'))
for k in ('1041', '1042'):
    print(k, json.dumps(R1.get(k), default=float)[:400], flush=True)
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
def cast_err(x, scale, fmt=E4M3FN_B):
    xf = np.asarray(x, dtype=np.float64).ravel()
    xf = xf[np.isfinite(xf)]
    _, deq, kind = fmt.quantize(xf / scale)
    deqc = np.where(kind == 0, deq, np.sign(xf) * fmt.max_finite) * scale
    den = float((xf ** 2).sum())
    return math.sqrt(float(((deqc - xf) ** 2).sum()) / den) if den > 0 else 0.0
def amax_scale(x, fmt=E4M3FN_B):
    xf = np.abs(np.asarray(x, dtype=np.float64).ravel()); xf = xf[np.isfinite(xf)]
    a = xf.max() if xf.size else 0.0
    return a / fmt.max_finite if a > 0 else 1.0
rng = np.random.default_rng(808)
QW = load_bin(f'{OUT}/act2_qwen4.bin')
def ma_observer(stream, mom):
    est = stream[0]
    for x in stream[1:]: est = mom * est + (1 - mom) * x
    return est
# streams from window amaxes
streams = {}
for k, v in QW.items():
    if k.endswith('|P') and v.size >= 100:
        b = base_name(k)
        pts = [np.abs(v).max()]; ok = True
        for w in range(8):
            wv = QW.get(f'{b}|W{w}')
            if wv is None or wv.size < 100: ok = False; break
            pts.append(np.abs(wv).max())
        if ok: streams[b] = np.array(pts)
print('streams', len(streams), flush=True)
# 1058 repair: 3 chunks
d58 = []
for k, st in list(streams.items())[:60]:
    full = ma_observer(st, 0.9)
    chunks = [ma_observer(c, 0.9) for c in np.array_split(st, 3) if len(c) >= 2]
    if chunks: d58.append(abs(full - np.mean(chunks)) / full)
print('RESULT 1058', json.dumps({'median_rel_scale_diff': float(np.median(d58)) if d58 else None}), flush=True)
# 1059 repair: finite-filtered tensors, nanmedian
res = {}
TQ = [(base_name(k), v.astype(np.float64)) for k, v in QW.items() if k.endswith('|P') and v.size >= 8000]
for bs in (256, 4096, 16384):
    ests = []
    for b, v in TQ[:40]:
        vv = v[np.isfinite(v)]
        if vv.size < 8000: continue
        ests.append(np.median([np.abs(vv[rng.integers(0, vv.size, bs)]).max() for _ in range(5)]) / np.abs(vv).max())
    res[str(bs)] = float(np.nanmedian(ests)) if ests else None
print('RESULT 1059', json.dumps({'amax_estimate_ratio_by_batch': res}), flush=True)
# 1077 repair: per-layer size sensitivity across ALL layers
layer_rows = {}
for b, v in TQ:
    m = re.search(r'-(\d+)$', b)
    if not m: continue
    L = int(m.group(1))
    vv = v[np.isfinite(v)]
    if vv.size < 8000: continue
    idx = rng.permutation(vv.size)
    cal, held = vv[idx[:4096]], vv[idx[4096:8192]]
    e100 = cast_err(held, amax_scale(cal[:100]))
    e8000 = cast_err(held, amax_scale(vv))
    layer_rows.setdefault(L, []).append((e100, e8000))
layers = sorted(layer_rows)
sens = {L: float(np.mean([a - b for a, b in layer_rows[L]])) for L in layers}
base_err = {L: float(np.mean([b for a, b in layer_rows[L]])) for L in layers}
# allocation: total budget B samples; error(n) interpolated log-linear between (100, e100) and (8000, e8000)
def err_at(L, n):
    e100, e8000 = float(np.mean([a for a, b in layer_rows[L]])), float(np.mean([b for a, b in layer_rows[L]]))
    if n <= 100: return e100
    if n >= 8000: return e8000
    t = (math.log(n) - math.log(100)) / (math.log(8000) - math.log(100))
    return e100 + t * (e8000 - e100)
B = 1000 * len(layers)
uni = sum(err_at(L, B // len(layers)) for L in layers)
tot = sum(max(sens[L], 0) for L in layers) or 1.0
wei = sum(err_at(L, max(50, int(B * max(sens[L], 0) / tot))) for L in layers)
print('RESULT 1077', json.dumps({'layers': len(layers), 'uniform_total': float(uni),
                                 'sensitivity_weighted_total': float(wei),
                                 'sensitivity_range': [float(min(sens.values())), float(max(sens.values()))]}), flush=True)
# 1082 repair: strip phase from keys
res = {'early': [], 'own': []}
for k, v in QW.items():
    if not k.endswith('|P'): continue
    b = base_name(k)
    if not b.startswith('cache'): continue
    w1 = QW.get(f'{b}|W1')
    for w in (4, 6, 7):
        late = QW.get(f'{b}|W{w}')
        if w1 is None or late is None or late.size < 5000 or w1.size < 100: continue
        res['early'].append(cast_err(late[:8192], amax_scale(w1)))
        res['own'].append(cast_err(late[:8192], amax_scale(late)))
print('RESULT 1082', json.dumps({'w1_scale_on_late_windows': float(np.median(res['early'])) if res['early'] else None,
                                 'own_scale': float(np.median(res['own'])) if res['own'] else None,
                                 'pairs': len(res['own'])}), flush=True)
print('ALL DONE', flush=True)
