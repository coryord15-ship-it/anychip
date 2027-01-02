#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, CALIB standard remainder (PC): 1044, 1045 (simulations),
1048 (cross-model transfer), 1066 (window staleness on real captures),
1078 (end-to-end calibration, VM part inline), 1088 (teacher->student scales).
fp8bulk embedded verbatim."""
import json, math, os, re, struct
import numpy as np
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
RES = {}
def out(n, **kw):
    RES[str(n)] = kw
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:360], flush=True)
def q8(x, s=None):
    xf = np.asarray(x, dtype=np.float64)
    if s is None:
        v = np.abs(xf[np.isfinite(xf)]); s = v.max() / 448.0 if v.size else 1.0
    _, dq, kind = E4M3FN_B.quantize(xf / s)
    return np.where(kind == 0, dq, np.sign(xf) * 448.0) * s
def rel(a, b):
    d = float((np.asarray(b, dtype=np.float64) ** 2).sum())
    return math.sqrt(float(((np.asarray(a, dtype=np.float64) - b) ** 2).sum()) / d) if d > 0 else 0.0
def cast_err(x, s=None): return rel(q8(x, s), x)
def amax_scale(x):
    v = np.abs(np.asarray(x, dtype=np.float64)); v = v[np.isfinite(v)]
    return v.max() / 448.0 if v.size else 1.0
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
rng = np.random.default_rng(31)
# 1044: staleness during training - weights drift at a fixed rate, scales frozen
W = rng.standard_normal((512, 512))
X = rng.standard_normal((256, 512))
res = {}
s0_ = amax_scale(X @ W.T)
for steps in (0, 10, 50, 200, 1000):
    Wd = W + np.cumsum(np.ones((steps, 512, 512)) * 0.0, axis=0)[-1] if steps else W
    Wd = W + rng.standard_normal(W.shape) * (0.002 * math.sqrt(steps))
    A = X @ Wd.T
    res[f'steps{steps}'] = {'frozen_scale': cast_err(A, s0_), 'fresh_scale': cast_err(A)}
out(1044, **res, note='drift model: random-walk weight updates, sigma 0.002/sqrt-step on unit-variance weights')
# 1045: checkpoint survival - scales from early/mid/late checkpoints on final weights
traj = [W]
for i in range(9): traj.append(traj[-1] + rng.standard_normal(W.shape) * 0.02)
A = {i: X @ traj[i].T for i in (0, 4, 9)}
res = {}
for src in (0, 4, 9):
    res[f'scale_from_ckpt{src}'] = cast_err(A[9], amax_scale(A[src]))
res['own'] = cast_err(A[9])
out(1045, **res)
# 1066: staleness on real captures - W0-fitted scales applied at W1..W7, pooled act2
QW = load_bin(f'{OUT}/act2_qwen4.bin')
def base_name(k):
    b = k.split('|')[0]
    return re.sub(r'\s*\((view|permuted|reshaped|transposed)\)\s*$', '', b)
def pool(E, phase, limit=400000):
    vs = []
    for k, v in E.items():
        if k.endswith('|' + phase) and not base_name(k).startswith(('cache_', 'ffn_moe')):
            vs.append(v.astype(np.float64))
    return np.concatenate(vs)[:limit] if vs else np.array([])
res = {}
p0 = pool(QW, 'P')
s_p = amax_scale(p0)
for w in range(8):
    pw = pool(QW, f'W{w}')
    if pw.size < 10000: continue
    res[f'W{w}'] = {'age0_scale': cast_err(pw, s_p), 'own_scale': cast_err(pw)}
out(1066, **res, note='windows are consecutive generation segments of the same run - age measured in windows')
# 1048: transfer - within-model (layer->layer) vs cross-model (Qwen4->Glimmer)
GL = load_bin(f'{OUT}/act_glimmer.bin')
def stem_layer(E, stem, L):
    v = E.get(f'{stem}-{L}|P')
    if v is None: v = E.get(f'{stem}-{L}')
    return v.astype(np.float64) if v is not None and v.size >= 2000 else None
def pool_gl(E, limit=100000):
    vs = [v.astype(np.float64) for k, v in E.items() if k.startswith('ffn_up-')]
    return np.concatenate(vs)[:limit] if vs else np.array([])
res = {'within_model': [], 'cross_model': []}
for L in (8, 16, 24, 32):
    q = stem_layer(QW, 'ffn_up', L)
    g = stem_layer(GL, 'ffn_up', L)
    q2 = stem_layer(QW, 'ffn_up', L + 4)
    if q is None or g is None: continue
    if q2 is not None: res['within_model'].append(cast_err(q2, amax_scale(q)) / cast_err(q2))
    res['cross_model'].append(cast_err(q, amax_scale(g)) / cast_err(q))
out(1048, within_model_penalty=float(np.mean(res['within_model'])) if res['within_model'] else None,
    cross_model_penalty=float(np.mean(res['cross_model'])) if res['cross_model'] else None,
    note='penalty = transfer error / own-scale error; same-family-different-size arm unavailable (only two models captured) - within-model layer transfer is the same-family proxy')
# 1088: teacher (Glimmer) per-layer amax profile -> student (Qwen4) by relative depth
res = {'teacher_profile': [], 'own': []}
for L in (4, 12, 20, 28, 36):
    q = stem_layer(QW, 'ffn_up', L)
    g = stem_layer(GL, 'ffn_up', L)
    if q is None or g is None: continue
    # teacher scale adjusted by the student's global amax ratio (the standard transfer recipe)
    ratio = amax_scale(pool(QW, 'P', 100000)) / amax_scale(pool_gl(GL))
    res['teacher_profile'].append(cast_err(q, amax_scale(g) * ratio))
    res['own'].append(cast_err(q))
out(1088, teacher_calibrated=float(np.mean(res['teacher_profile'])), own_calibrated=float(np.mean(res['own'])))
# 1078: end-to-end calibration - later layers calibrated on quantised earlier outputs
# independent vs e2e differ in WHERE scales for layer li are fitted: on clean inputs vs on quantised-chain inputs
def chain_e2e():
    Ws = [rng.standard_normal((256, 256)) * 0.1 for _ in range(6)]
    h = rng.standard_normal((256, 256))
    ref = h
    for Wl in Ws: ref = np.tanh(ref @ Wl)
    # independent: activation scales fitted on the CLEAN chain's activations
    clean = [h]; z = h
    for Wl in Ws:
        z = np.tanh(z @ Wl); clean.append(z)
    got = h
    for li, Wl in enumerate(Ws):
        s_fit = amax_scale(clean[li])
        got = np.tanh(q8(got, s_fit) @ q8(Wl))
    ind = rel(got, ref)
    # e2e: activation scales fitted on the QUANTISED chain's own activations (self-consistent)
    got = h; z = h
    for li, Wl in enumerate(Ws):
        s_fit = amax_scale(z)
        z = np.tanh(q8(z, s_fit) @ q8(Wl))
    e2e = rel(z, ref)
    return ind, e2e
ind, e2e = chain_e2e()
out(1078, independent_calibration=ind, end_to_end_calibration=e2e)
json.dump(RES, open(f'{OUT}/calib_std1.json', 'w'), default=float)
print('ALL DONE', flush=True)
