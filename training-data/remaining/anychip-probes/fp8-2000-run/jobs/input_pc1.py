#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, INPUT capture tranche (PC, numpy on fp8cap/act2 reservoirs).
Cells: 854, 855, 881, 882, 917, 918, 925, 926, 939-943.
Clamped metric throughout (overflow clamped to max finite, shares printed)."""
import json, math, re, struct, sys
import numpy as np
# ---- fp8bulk verbatim copy (PC jobs cannot see the VM harness path) ----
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

OUT = os.path.expanduser('~/fp8-2000-run-out')
F = {'e4m3': E4M3FN_B, 'e5m2': E5M2_B}
RES = {}
def out(n, **kw):
    RES[str(n)] = kw
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:400], flush=True)

def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            arr = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
            entries[name] = arr
    return entries

def qerr(fmt, x, scale=None):
    xf = np.asarray(x, dtype=np.float64).ravel()
    if scale is None:
        a = np.abs(xf).max() if xf.size else 0.0
        scale = a / fmt.max_finite if a > 0 else 1.0
    _, deq, kind = fmt.quantize(xf / scale)
    deqc = np.where(kind == 0, deq, np.sign(xf) * fmt.max_finite) * scale
    denom = float((xf ** 2).sum())
    relc = math.sqrt(float(((deqc - xf) ** 2).sum()) / denom) if denom > 0 else 0.0
    return relc, float((kind != 0).mean())

def base_name(k):
    b = k.split('|')[0]
    b = re.sub(r'\s*\((view|permuted|reshaped|transposed)\)\s*$', '', b)
    return b

print('OUT DIR:', sorted(os.listdir(OUT)), flush=True)
QW2 = load_bin(f'{OUT}/act2_qwen4.bin')
GLB = load_bin(f'{OUT}/act_glimmer_base.bin')
QC = load_bin(f'{OUT}/act2_qwen4_code.bin')
GL1 = load_bin(f'{OUT}/act_glimmer_base.bin')
print('qwen4 classes sample:', [k for k in list(QW2)[:6]], flush=True)
print('glimmer classes sample:', [k for k in list(GLB)[:6]], flush=True)

def pool(E, pred, phase=None):
    vals = []
    for k, v in E.items():
        if phase and not k.endswith('|' + phase): continue
        if pred(base_name(k)): vals.append(v)
    return np.concatenate(vals) if vals else np.array([])

rng = np.random.default_rng(99)
# ---- 854: real Glimmer activations vs moment-matched gaussian (per-tensor pools)
row = {}
for tag, pred in (('ffn', lambda b: 'ffn' in b), ('attn', lambda b: 'attn' in b)):
    x = pool(GLB, pred)
    if x.size < 10000: continue
    xs = x[:200000]
    syn = rng.standard_normal(xs.shape) * xs.std() + xs.mean()
    row[tag] = {nm: {'real': qerr(f, xs)[0], 'synthetic_matched': qerr(f, syn)[0]} for nm, f in F.items()}
    row[tag]['n'] = int(xs.size)
out(854, **row)
# ---- 855: Qwen4 MoE expert inputs vs moment-matched synthetic
x = pool(QW2, lambda b: 'moe' in b or 'exp' in b, 'P')
if x.size > 10000:
    xs = x[:200000]
    syn = rng.standard_normal(xs.shape) * xs.std() + xs.mean()
    out(855, n_pool=int(xs.size), **{nm: {'real_moe': qerr(f, xs)[0], 'synthetic_matched': qerr(f, syn)[0]} for nm, f in F.items()})
else:
    out(855, insufficient_pool=int(x.size))
# ---- 881/939: error vs decode window (W0..W7 reservoirs), cache + attn classes
win = {}
for w in range(8):
    for tag, pred in (('cache', lambda b: b.startswith('cache_')), ('attn', lambda b: 'attn' in b and not b.startswith('cache'))):
        x = pool(QW2, pred, f'W{w}')
        if x.size > 2000:
            win.setdefault(tag, {})[str(w)] = {nm: qerr(f, x[:100000])[0] for nm, f in F.items()}
out(881, windows=win)
if 'cache' in win and '0' in win['cache']:
    out(939, cache_first_window=win['cache'].get('0'), cache_late_windows={k: v for k, v in win['cache'].items() if k in ('6', '7')},
        attn_first_window=win.get('attn', {}).get('0'), note='W0 = first 32 decode tokens (warmup), W6/W7 = steady state')
# ---- 882: outlier first appearance: per-window tail ratio (max / p99.9) on cache pools
row = {}
for tag, pred in (('cache_k', lambda b: b.startswith('cache_k')), ('cache_v', lambda b: b.startswith('cache_v'))):
    tr = {}
    for w in range(8):
        x = pool(QW2, pred, f'W{w}')
        if x.size > 2000:
            ax = np.abs(x); tr[str(w)] = float(ax.max() / max(np.percentile(ax, 99.9), 1e-300))
    row[tag] = tr
out(882, tail_ratio_by_window=row)
# ---- 917/918: shuffles on the full ffn_norm-24 / attn_norm-24 saves if present
fulls = {}
for fn in os.listdir(OUT):
    if 'full_' in fn and fn.endswith('.f32'):
        raw = np.fromfile(f'{OUT}/{fn}', dtype=np.float32)
        for hid in (5120, 4096, 6144, 7168, 2048, 3072):
            if raw.size % hid == 0 and raw.size // hid > 50:
                fulls[fn] = raw.reshape(-1, hid).copy(); break
print('full saves:', {k: v.shape for k, v in fulls.items()}, flush=True)
if fulls:
    fn0 = sorted(fulls)[0]; X = fulls[fn0].astype(np.float64)
    if X.ndim == 2 and X.shape[0] > 50 and X.shape[1] > 50:
        B = rng.standard_normal((X.shape[1], 128)) * 0.05
        def gerr(A):
            ref = A @ B
            _, Aq, _ = F['e4m3'].quantize(A / (np.abs(A).max() / 448.0))
            Aq = Aq * (np.abs(A).max() / 448.0)
            _, Bq, _ = F['e4m3'].quantize(B / (np.abs(B).max() / 448.0))
            Bq = Bq * (np.abs(B).max() / 448.0)
            return float(np.linalg.norm(Aq @ Bq - ref) / np.linalg.norm(ref))
        e0 = gerr(X)
        Xc = X.copy()
        for j in range(X.shape[1]): rng.shuffle(Xc[:, j])   # shuffle across tokens within channel? no: across channels below
        Xch = np.apply_along_axis(rng.permutation, 1, X)     # shuffle across channels (per token)
        Xt = np.apply_along_axis(rng.permutation, 0, X)      # shuffle across tokens (per channel)
        out(917, file=fn0, shape=list(X.shape), orig=e0, shuffled_channels=gerr(Xch))
        out(918, file=fn0, shape=list(X.shape), orig=e0, shuffled_tokens=gerr(Xt))
# ---- 925: MoE vs dense fragility (sensitivity = gauss-fit scale err / amax err)
def fragility(x):
    r = {}
    for nm, f in F.items():
        a = np.abs(x); mu, sd = x.mean(), x.std()
        gscale = (abs(mu) + 5 * sd) / f.max_finite
        r[nm] = {'amax': qerr(f, x)[0], 'gaussfit': qerr(f, x, gscale)[0]}
        r[nm]['ratio'] = r[nm]['gaussfit'] / max(r[nm]['amax'], 1e-300)
    return r
moe = pool(QW2, lambda b: 'moe' in b or 'exp' in b, 'P')
dense = pool(GLB, lambda b: 'ffn' in b)
if moe.size > 10000 and dense.size > 10000:
    out(925, moe=fragility(moe[:200000]), dense_glimmer_ffn=fragility(dense[:200000]))
# ---- 926: code vs prose, matched classes
row = {}
common = 0; diffs = {'e4m3': [], 'e5m2': []}
for k in QW2:
    if k in QC and QW2[k].size > 2000:
        common += 1
        for nm, f in F.items():
            diffs[nm].append(qerr(f, QC[k][:100000])[0] - qerr(f, QW2[k][:100000])[0])
if common:
    out(926, classes=common, **{nm: {'mean_code_minus_prose': float(np.mean(diffs[nm])),
                                     'median': float(np.median(diffs[nm]))} for nm in F})
# ---- 940: tail sensitivity per layer (cache_k_l<N> + ffn classes with layer ids)
lay = {}
for k, v in QW2.items():
    m = re.match(r'^(cache_k|cache_v|ffn|attn).*?-(\d+)\|P$', k)
    if m and v.size > 2000:
        L = int(m.group(2))
        fr = fragility(v[:100000])
        lay.setdefault(L, []).append(fr['e4m3']['ratio'])
if lay:
    xs = sorted(lay); ys = [float(np.mean(lay[x])) for x in xs]
    slope = float(np.polyfit(xs, ys, 1)[0]) if len(xs) > 2 else None
    out(940, layers=xs, e4m3_fragility_ratio=ys, slope_per_layer=slope)
# ---- 941: attention vs MLP block sensitivity spread
att = pool(QW2, lambda b: 'attn' in b and not b.startswith('cache'), 'P')
mlp = pool(QW2, lambda b: 'ffn' in b, 'P')
if att.size > 10000 and mlp.size > 10000:
    out(941, attn=fragility(att[:200000]), mlp=fragility(mlp[:200000]))
# ---- 942: embedding outputs sensitivity
emb = pool(QW2, lambda b: 'emb' in b or 'token' in b, 'P')
if emb.size > 5000:
    out(942, embedding=fragility(emb[:200000]), n_pool=int(emb.size))
else:
    out(942, insufficient_pool=int(emb.size))
# ---- 943: post-norm vs pre-norm (residual) sensitivity spread
post = pool(QW2, lambda b: 'norm' in b, 'P')
pre = pool(QW2, lambda b: ('hc_' in b or 'resid' in b or b.endswith('_in')), 'P')
res = {}
if post.size > 10000: res['post_norm'] = fragility(post[:200000])
if pre.size > 10000: res['pre_norm_pool'] = fragility(pre[:200000])
res['n_post'] = int(post.size); res['n_pre'] = int(pre.size)
out(943, **res)
json.dump(RES, open(f'{OUT}/input_pc1.json', 'w'), default=float)
print('ALL DONE', flush=True)
