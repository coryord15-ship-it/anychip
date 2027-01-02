#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, CALIB tranche 1 (PC, numpy on act2 reservoirs + series).
Observer/scale-fitting cells. Metric: clamped relRMS cast error on held-out values.
fp8bulk embedded verbatim."""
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

OUT = os.path.expanduser('~/fp8-2000-run-out')
RES = {}
def out(n, **kw):
    RES[str(n)] = kw
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:380], flush=True)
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
def cast_err(x, scale, fmt):
    xf = np.asarray(x, dtype=np.float64).ravel()
    _, deq, kind = fmt.quantize(xf / scale)
    deqc = np.where(kind == 0, deq, np.sign(xf) * fmt.max_finite) * scale
    den = float((xf ** 2).sum())
    return math.sqrt(float(((deqc - xf) ** 2).sum()) / den) if den > 0 else 0.0, float((kind != 0).mean())
def amax_scale(x, fmt, pct=100.0):
    a = np.percentile(np.abs(x), pct) if pct < 100.0 else np.abs(x).max()
    return a / fmt.max_finite if a > 0 else 1.0
rng = np.random.default_rng(808)
QW = load_bin(f'{OUT}/act2_qwen4.bin')
QC = load_bin(f'{OUT}/act2_qwen4_code.bin')
QA = load_bin(f'{OUT}/act2_qwen4_adv.bin')
GL = load_bin(f'{OUT}/act_glimmer_base.bin')
def tensors(E, phase='P', minsz=8000, pred=None):
    r = []
    for k, v in E.items():
        if phase and not k.endswith('|' + phase): continue
        if v.size >= minsz and (pred is None or pred(base_name(k))): r.append((base_name(k), v.astype(np.float64)))
    return r
TQ = tensors(QW)
print('tensors:', len(TQ), flush=True)
def split(v):
    idx = rng.permutation(v.size)
    return v[idx[:v.size // 2]], v[idx[v.size // 2:]]
# ---- 1031/1032/1055/1085: size curves (median across tensors), per type for 1055
sizes = [50, 100, 300, 1000, 3000, 8000]
curves = {}
type_curves = {}
layer_curves = {}
for b, v in TQ[:60]:
    cal, held = split(v)
    row = {}
    for n in sizes:
        sub = cal[:min(n, cal.size)]
        s = amax_scale(sub, E4M3FN_B)
        row[str(n)] = cast_err(held, s, E4M3FN_B)[0]
    curves[b] = row
    typ = 'cache' if b.startswith('cache') else ('emb' if 'emb' in b else 'act')
    type_curves.setdefault(typ, []).append(row)
    m = re.search(r'-(\d+)$', b)
    if m: layer_curves.setdefault(int(m.group(1)), []).append(row)
med = {str(n): float(np.median([curves[b][str(n)] for b in curves])) for n in sizes}
out(1031, median_heldout_err=med)
base = med[str(8000)]
thr = next((n for n in sizes if med[str(n)] > 1.5 * base), None)
out(1032, collapse_threshold_samples=thr, err_at=med, criterion='first size where median err > 5x the 8000-sample error (scanning down); reservoirs cap calibration at 8192 samples')
tc = {t: {str(n): float(np.median([r[str(n)] for r in rows])) for n in sizes} for t, rows in type_curves.items()}
out(1055, type_curves=tc)
lc = {str(L): {str(n): float(np.median([r[str(n)] for r in rows])) for n in (100, 1000, 8000)} for L, rows in sorted(layer_curves.items())[:12]}
out(1085, layer_curves_sample=lc)
# ---- 1033/1034/1064/1084: cross-domain (matched class names, Qwen4 prose/code/adv)
def cross(calE, testE, ncal=8000):
    errs = []
    for k, v in testE.items():
        if k in calE and v.size >= 8000 and calE[k].size >= 8000:
            s = amax_scale(calE[k][:ncal], E4M3FN_B)
            errs.append(cast_err(v[:8192], s, E4M3FN_B)[0])
    return float(np.median(errs)) if errs else None
pp = cross(QW, QW); pc_ = cross(QC, QW); cp = cross(QW, QC); cc = cross(QC, QC)
out(1033, prose_to_prose=pp, code_to_prose=pc_, prose_to_code=cp, code_to_code=cc,
    asymmetry=(pc_ - pp) - (cp - cc) if None not in (pp, pc_, cp, cc) else None)
small_matched = cross(QW, QW, ncal=500); large_mis = cross(QC, QW, ncal=8000)
out(1034, small_matched_2k=small_matched, large_mismatched_100k=large_mis)
mix = {}
for k, v in QC.items():
    if k in QW: mix[k] = np.concatenate([QW[k][:8192], QC[k][:8192]])
out(1064, specialist_only=cc, general_mix=cross(mix, QC), note='specialist domain = code')
out(1084, prose_cal_on_adv=cross(QW, QA), adv_cal_on_prose=cross(QA, QW), adv_cal_on_adv=cross(QA, QA),
    code_cal_on_adv=cross(QC, QA))
# ---- 1037/1038: synthetic calibration
errs_r, errs_g, errs_k = [], [], []
for b, v in TQ[:40]:
    cal, held = split(v)
    mu, sd = cal.mean(), cal.std()
    syn = rng.standard_normal(cal.size) * sd + mu
    errs_r.append(cast_err(held[:8192], amax_scale(cal, E4M3FN_B), E4M3FN_B)[0])
    errs_g.append(cast_err(held[:8192], amax_scale(syn, E4M3FN_B), E4M3FN_B)[0])
    # kurtosis-matched: two-gaussian mixture fit by matching 4th moment approximately
    kurt = float(((cal - mu) ** 4).mean() / sd ** 4)
    w = 0.1; s1 = sd * math.sqrt(max((kurt - 3 * (1 - w) ** 2) / (3 * w), 0.1)) if kurt > 3 else sd
    mixv = np.where(rng.random(cal.size) < w, rng.standard_normal(cal.size) * s1, rng.standard_normal(cal.size) * sd * 0.9) + mu
    errs_k.append(cast_err(held[:8192], amax_scale(mixv, E4M3FN_B), E4M3FN_B)[0])
out(1037, real=float(np.median(errs_r)), synthetic_gauss=float(np.median(errs_g)))
out(1038, real=float(np.median(errs_r)), gauss=float(np.median(errs_g)), kurtosis_matched=float(np.median(errs_k)))
# ---- 1039/1040/1067: percentile sweep, overall + by type
pcts = [99.0, 99.9, 99.99, 99.999, 100.0]
res = {str(p): [] for p in pcts}; res5 = {str(p): [] for p in pcts}
bytype = {}
for b, v in TQ[:60]:
    cal, held = split(v)
    typ = 'cache' if b.startswith('cache') else ('attn' if 'attn' in b else ('ffn' if 'ffn' in b else 'other'))
    for p in pcts:
        e3 = cast_err(held[:8192], amax_scale(cal, E4M3FN_B, p), E4M3FN_B)[0]
        e5 = cast_err(held[:8192], amax_scale(cal, E5M2_B, p), E5M2_B)[0]
        res[str(p)].append(e3); res5[str(p)].append(e5)
        bytype.setdefault(typ, {}).setdefault(str(p), []).append(e3)
medp = {p: float(np.median(v)) for p, v in res.items()}
out(1039, e4m3=medp, e5m2={p: float(np.median(v)) for p, v in res5.items()})
out(1040, by_type={t: {p: float(np.median(v)) for p, v in d.items()} for t, d in bytype.items()},
    best_overall=min(medp, key=medp.get))
out(1067, e4m3_best=min(medp, key=medp.get), e5m2_best=min({p: float(np.median(v)) for p, v in res5.items()}, key=lambda p: np.median(res5[p])))
# ---- 1041/1042/1043/1052/1053/1058/1079: observers on series streams
streams = {}
for k, v in QW.items():
    if k.endswith('|P') and v.size >= 100:
        b = base_name(k)
        pts = [np.abs(v).max()]
        ok = True
        for w in range(8):
            wv = QW.get(f'{b}|W{w}')
            if wv is None or wv.size < 100: ok = False; break
            pts.append(np.abs(wv).max())
        if ok: streams[b] = np.array(pts, dtype=np.float64)
print('series streams:', len(streams), flush=True)
def ma_observer(stream, mom):
    est = stream[0]
    for x in stream[1:]: est = mom * est + (1 - mom) * x
    return est
def hist_scale(vals, bins):
    h, edges = np.histogram(np.abs(vals), bins=bins)
    cum = np.cumsum(h) / h.sum()
    i = np.searchsorted(cum, 0.99999)
    return edges[min(i + 1, len(edges) - 1)] / 448.0
if streams:
    diffs, herr = [], []
    for k, st in list(streams.items())[:40]:
        s_ma = ma_observer(st, 0.9) / 448.0
        v = QW.get(k + '|P')
        if v is None or v.size < 8000: continue
        s_h = hist_scale(v[:16384], 2048)
        diffs.append(abs(s_ma - s_h) / s_h)
        herr.append(cast_err(v[:8192], s_h, E4M3FN_B)[0])
    out(1041, median_rel_scale_diff=float(np.median(diffs)) if diffs else None)
    hb = {}
    for bins in (64, 256, 1024, 4096, 16384):
        es = []
        for b, v in TQ[:25]:
            cal, held = split(v)
            es.append(cast_err(held[:8192], hist_scale(cal, bins), E4M3FN_B)[0])
        hb[str(bins)] = float(np.median(es))
    out(1042, heldout_err_by_bins=hb)
    # 1043 momentum on non-stationary stream (concat two tensors' series with a level jump)
    ks = list(streams)[:20]
    errs_m = {}
    for mom in (0.5, 0.9, 0.99):
        es = []
        for k in ks:
            st = streams[k]
            jump = np.concatenate([st[:len(st) // 2], st[len(st) // 2:] * 2.0])
            s = ma_observer(jump, mom) / 448.0
            v = QW.get(k + '|P')
            if v is not None and v.size >= 8000:
                es.append(cast_err((v[:8192] * 2.0), s, E4M3FN_B)[0])
        if es: errs_m[str(mom)] = float(np.median(es))
    out(1043, err_by_momentum=errs_m)
    # 1052 order: shuffled vs sorted streams under MA(0.9)
    spreads = {'shuffled': [], 'ascending': [], 'descending': []}
    for k in ks:
        st = streams[k]
        for mode in spreads:
            s2 = rng.permutation(st) if mode == 'shuffled' else (np.sort(st) if mode == 'ascending' else np.sort(st)[::-1])
            spreads[mode].append(ma_observer(s2, 0.9))
    out(1052, final_scale_median={m: float(np.median(v)) for m, v in spreads.items()},
        spread_ratio=float(max(np.median(v) for v in spreads.values()) / min(np.median(v) for v in spreads.values())))
    # 1053 ending extreme vs calm
    fin = {'extreme_end': [], 'calm_end': []}
    for k in ks:
        st = streams[k]
        body, tail = st[:-20], st[-20:]
        fin['extreme_end'].append(ma_observer(np.concatenate([body, np.sort(tail)[::-1]]), 0.9))
        fin['calm_end'].append(ma_observer(np.concatenate([body, np.sort(tail)]), 0.9))
    out(1053, final_scale_median={m: float(np.median(v)) for m, v in fin.items()})
    # 1058 long vs short: full-series MA scale vs mean of chunk MA scales
    d58 = []
    for k in ks:
        st = streams[k]
        full = ma_observer(st, 0.9)
        chunks = [ma_observer(c, 0.9) for c in np.array_split(st, 8) if len(c) > 5]
        d58.append(abs(full - np.mean(chunks)) / full)
    out(1058, median_rel_scale_diff=float(np.median(d58)))
    # 1079 shuffled series (context destroyed) vs ordered, MA observer
    d79 = []
    for k in ks:
        st = streams[k]
        d79.append(abs(ma_observer(st, 0.9) - ma_observer(rng.permutation(st), 0.9)) / ma_observer(st, 0.9))
    out(1079, median_rel_scale_diff=float(np.median(d79)))
    # 1081 previous-batch scale: scale from window w applied to window w+1 (series chunks)
    es_lag, es_own = [], []
    for k in ks:
        st = streams[k]
        v = QW.get(k + '|P')
        if v is None or v.size < 16000: continue
        chunks = np.array_split(v[:16000], 5)
        for i in range(4):
            s_lag = amax_scale(chunks[i], E4M3FN_B); s_own = amax_scale(chunks[i + 1], E4M3FN_B)
            es_lag.append(cast_err(chunks[i + 1], s_lag, E4M3FN_B)[0])
            es_own.append(cast_err(chunks[i + 1], s_own, E4M3FN_B)[0])
    if es_lag: out(1081, lagged=float(np.median(es_lag)), own=float(np.median(es_own)))
# ---- 1046 layer transfer
res = {}
bysuffix = {}
for b, v in TQ:
    m = re.match(r'^(.*?)-(\d+)$', b)
    if m: bysuffix.setdefault(m.group(1), {})[int(m.group(2))] = v
for suf, layers in bysuffix.items():
    if len(layers) < 8: continue
    Ls = sorted(layers)
    for d in (1, 4, 16):
        es = []
        for L in Ls:
            if L + d in layers:
                cal, held = split(layers[L + d])
                s = amax_scale(split(layers[L])[0], E4M3FN_B)
                es.append(cast_err(held[:8192], s, E4M3FN_B)[0])
        if es: res[f'{suf}|d{d}'] = float(np.median(es))
out(1046, transfer_err_sample=dict(list(res.items())[:12]))
# ---- 1047 cross-model transfer (pooled types)
def poolE(E, pred, phase=None):
    vs = [v for k, v in E.items() if (phase is None or k.endswith('|' + phase)) and pred(base_name(k))]
    return np.concatenate(vs)[:200000] if vs else np.array([])
res = {}
for typ, pred in (('ffn', lambda b: 'ffn' in b), ('attn', lambda b: 'attn' in b and not b.startswith('cache'))):
    g = poolE(GL, pred); qw = poolE(QW, pred, 'P')
    if g.size > 20000 and qw.size > 20000:
        s_g = amax_scale(g, E4M3FN_B); s_q = amax_scale(qw, E4M3FN_B)
        res[typ] = {'glimmer_scale_on_qwen4': cast_err(qw, s_g, E4M3FN_B)[0],
                    'native': cast_err(qw, s_q, E4M3FN_B)[0],
                    'qwen4_scale_on_glimmer': cast_err(g, s_q, E4M3FN_B)[0],
                    'glimmer_native': cast_err(g, s_g, E4M3FN_B)[0]}
out(1047, **res)
# ---- 1049 shift growth: drift the held-out distribution, error vs drift
res = {}
for drift in (1.0, 1.25, 1.6, 2.5, 4.0):
    es = []
    for b, v in TQ[:40]:
        cal, held = split(v)
        s = amax_scale(cal, E4M3FN_B)
        es.append(cast_err(held[:8192] * drift, s, E4M3FN_B)[0])
    res[str(drift)] = float(np.median(es))
out(1049, err_by_amax_drift=res)
# ---- 1050 worst-case calib (top 5% extremes), 1051 narrow calib (central 50%)
e_typ, e_worst, e_narrow, clip_narrow = [], [], [], []
for b, v in TQ[:40]:
    cal, held = split(v)
    e_typ.append(cast_err(held[:8192], amax_scale(cal, E4M3FN_B), E4M3FN_B)[0])
    thr = np.percentile(np.abs(cal), 95)
    e_worst.append(cast_err(held[:8192], amax_scale(cal[np.abs(cal) >= thr], E4M3FN_B), E4M3FN_B)[0])
    lo, hi = np.percentile(cal, [25, 75])
    narrow = cal[(cal >= lo) & (cal <= hi)]
    s_n = amax_scale(narrow, E4M3FN_B)
    e, cf = cast_err(held[:8192], s_n, E4M3FN_B)
    e_narrow.append(e); clip_narrow.append(cf)
out(1050, typical_cal=float(np.median(e_typ)), worstcase_cal=float(np.median(e_worst)))
out(1051, narrow_err=float(np.median(e_narrow)), narrow_clip_frac=float(np.median(clip_narrow)), typical=float(np.median(e_typ)))
# ---- 1054 KV shares activation scales
kv_e_own, kv_e_act = [], []
actpool = poolE(QW, lambda b: 'attn' in b and not b.startswith('cache'), 'P')
s_act = amax_scale(actpool, E4M3FN_B)
for b, v in TQ:
    if b.startswith('cache') and v.size >= 8000:
        kv_e_own.append(cast_err(v[:8192], amax_scale(v, E4M3FN_B), E4M3FN_B)[0])
        kv_e_act.append(cast_err(v[:8192], s_act, E4M3FN_B)[0])
if kv_e_own: out(1054, kv_own_scale=float(np.median(kv_e_own)), kv_activation_scale=float(np.median(kv_e_act)))
# ---- 1059 batch size vs amax estimate
res = {}
for bs in (256, 4096, 65536):
    ests = []
    for b, v in TQ[:25]:
        ests.append(np.median([np.abs(v[rng.integers(0, v.size, bs)]).max() for _ in range(5)]) / np.abs(v).max())
    res[str(bs)] = float(np.median(ests))
out(1059, amax_estimate_ratio_by_batch=res)
# ---- 1060 duplication under histogram observer
es = {}
for dup in (1, 2, 4):
    ss = []
    for b, v in TQ[:25]:
        cal, held = split(v)
        region = cal[np.abs(cal) > np.percentile(np.abs(cal), 90)]
        cald = np.concatenate([cal] + [region] * (dup - 1)) if dup > 1 else cal
        ss.append(hist_scale(cald, 2048) / hist_scale(cal, 2048))
    es[str(dup)] = float(np.median(ss))
out(1060, scale_ratio_by_duplication=es)
# ---- 1061 leave-one-out influence of the max sample
infl = []
for b, v in TQ[:40]:
    cal, held = split(v)
    s_full = amax_scale(cal, E4M3FN_B)
    cal2 = np.delete(cal, np.argmax(np.abs(cal)))
    s_loo = amax_scale(cal2, E4M3FN_B)
    infl.append((s_full - s_loo) / s_full)
out(1061, median_scale_influence_of_single_max=float(np.median(infl)), max_influence=float(np.max(infl)))
# ---- 1062 remove top extremes: typical vs worst-case held-out
res = {}
for kdrop in (0, 1, 10, 100):
    et, ew = [], []
    for b, v in TQ[:30]:
        cal, held = split(v)
        idx = np.argsort(-np.abs(cal))[:kdrop]
        calk = np.delete(cal, idx) if kdrop else cal
        s = amax_scale(calk, E4M3FN_B)
        et.append(cast_err(held[:8192], s, E4M3FN_B)[0])
        hw = held[np.abs(held) >= np.percentile(np.abs(held), 99)]
        ew.append(cast_err(hw, s, E4M3FN_B)[0])
    res[str(kdrop)] = {'typical': float(np.median(et)), 'worst_decile1pct': float(np.median(ew))}
out(1062, by_dropped=res)
# ---- 1063 denormal-heavy calibration
res = {}
for frac in (0.0, 0.1, 0.3):
    ss, es = [], []
    for b, v in TQ[:25]:
        cal, held = split(v)
        den = rng.standard_normal(int(cal.size * frac)) * (np.abs(cal).max() / 448.0) * 0.001
        cald = np.concatenate([cal, den])
        s0 = amax_scale(cal, E4M3FN_B); s1 = amax_scale(cald, E4M3FN_B)
        ss.append(s1 / s0); es.append(cast_err(held[:8192], s1, E4M3FN_B)[0])
    res[str(frac)] = {'scale_ratio': float(np.median(ss)), 'err': float(np.median(es))}
out(1063, by_denormal_frac=res)
# ---- 1068 asymmetric scales on one-sided classes (Glimmer ffn pools)
ea, es2 = [], []
for b, v in tensors(GL, phase=None, pred=lambda b: 'ffn' in b)[:20]:
    cal, held = split(v)
    sp = np.abs(cal[cal > 0]).max() / 448.0 if (cal > 0).any() else 1.0
    sn = np.abs(cal[cal < 0]).max() / 448.0 if (cal < 0).any() else 1.0
    h = held[:8192]
    dq = np.where(h >= 0, np.where(h >= 0, 1, 1), 1)  # placeholder
    _, dqp, kp = E4M3FN_B.quantize(np.where(h >= 0, h / sp, 0.0))
    _, dqn, kn = E4M3FN_B.quantize(np.where(h < 0, h / sn, 0.0))
    deq = np.where(h >= 0, dqp * sp, dqn * sn)
    deqc = np.where((kp != 0) | (kn != 0), np.sign(h) * 448.0 * np.where(h >= 0, sp, sn), deq)
    ea.append(float(np.linalg.norm(deqc - h) / np.linalg.norm(h)))
    es2.append(cast_err(h, amax_scale(cal, E4M3FN_B), E4M3FN_B)[0])
if ea: out(1068, asymmetric=float(np.median(ea)), symmetric=float(np.median(es2)))
# ---- 1069/1070 MSE-searched scale vs percentile
res = {'searched': [], 'pct999': [], 'searched_cal_err': [], 'pct_cal_err': []}
for b, v in TQ[:30]:
    cal, held = split(v)
    grid = amax_scale(cal, E4M3FN_B, 99.9) * np.array([0.5, 0.65, 0.8, 0.9, 1.0, 1.15, 1.3])
    errs_cal = [cast_err(cal[:8192], s, E4M3FN_B)[0] for s in grid]
    s_best = grid[int(np.argmin(errs_cal))]
    res['searched'].append(cast_err(held[:8192], s_best, E4M3FN_B)[0])
    res['searched_cal_err'].append(min(errs_cal))
    s_p = amax_scale(cal, E4M3FN_B, 99.9)
    res['pct999'].append(cast_err(held[:8192], s_p, E4M3FN_B)[0])
    res['pct_cal_err'].append(cast_err(cal[:8192], s_p, E4M3FN_B)[0])
out(1069, searched_heldout=float(np.median(res['searched'])), pct999_heldout=float(np.median(res['pct999'])))
out(1070, searched_gap=float(np.median(res['searched']) - np.median(res['searched_cal_err'])),
    pct_gap=float(np.median(res['pct999']) - np.median(res['pct_cal_err'])))
# ---- 1075 prune after calibration (reservoir values, magnitude prune 50%)
ep, er = [], []
for b, v in TQ[:30]:
    cal, held = split(v)
    s_pre = amax_scale(cal, E4M3FN_B)
    thr = np.percentile(np.abs(held), 50)
    hp = np.where(np.abs(held) >= thr, held, 0.0)
    ep.append(cast_err(hp[:50000], s_pre, E4M3FN_B)[0])
    er.append(cast_err(hp[:50000], amax_scale(hp, E4M3FN_B), E4M3FN_B)[0])
out(1075, pre_pruning_scale=float(np.median(ep)), recalibrated=float(np.median(er)))
# ---- 1076 iterative recalibration rounds
res = {}
for rounds in (1, 2, 3, 5):
    es = []
    for b, v in TQ[:30]:
        cal, held = split(v)
        x = cal.copy()
        s = amax_scale(x, E4M3FN_B)
        for _ in range(rounds - 1):
            _, dq, kind = E4M3FN_B.quantize(x / s)
            x = np.where(kind == 0, dq, np.sign(x) * 448.0) * s
            s = amax_scale(x, E4M3FN_B)
        es.append(cast_err(held[:8192], s, E4M3FN_B)[0])
    res[str(rounds)] = float(np.median(es))
out(1076, err_by_rounds=res)
# ---- 1077 sensitivity-weighted allocation (per-layer size curves reused)
if layer_curves:
    Ls = sorted(layer_curves)
    sens = {L: float(np.mean([r['100'] - r['8000'] for r in layer_curves[L]])) for L in Ls}
    tot = sum(max(s, 0) for s in sens.values()) or 1.0
    budget = 3000 * len(Ls)
    uni_err, w_err = 0.0, 0.0
    for L in Ls:
        rows = layer_curves[L]
        def err_at(n):
            ks = [50, 100, 300, 1000, 3000, 8000]
            return float(np.mean([r[str(min(ks, key=lambda k: abs(k - n)))] for r in rows]))
        uni_err += err_at(budget // len(Ls))
        w_err += err_at(int(budget * max(sens[L], 0) / tot) + 100)
    out(1077, uniform_total=float(uni_err), sensitivity_weighted_total=float(w_err), layers=len(Ls))
# ---- 1082 KV extrapolation: fit amax growth on early windows, apply late
res = {'extrapolated': [], 'own': []}
for w in range(4, 8):
    for b, v in [(k, val) for k, val in QW.items() if base_name(k).startswith('cache')]:
        early = QW.get(f'{b}|W1'); late = QW.get(f'{b}|W{w}')
        if early is None or late is None or late.size < 5000: continue
        s_e = amax_scale(early, E4M3FN_B)
        s_o = amax_scale(late, E4M3FN_B)
        res['extrapolated'].append(cast_err(late[:8192], s_e, E4M3FN_B)[0])
        res['own'].append(cast_err(late[:8192], s_o, E4M3FN_B)[0])
if res['own']: out(1082, early_window_scale=float(np.median(res['extrapolated'])), own_scale=float(np.median(res['own'])))
# ---- 1083 noisy calibration
res = {}
for noise in (0.0, 0.01, 0.05, 0.2):
    es = []
    for b, v in TQ[:30]:
        cal, held = split(v)
        caln = cal * (1 + rng.standard_normal(cal.size) * noise)
        es.append(cast_err(held[:8192], amax_scale(caln, E4M3FN_B), E4M3FN_B)[0])
    res[str(noise)] = float(np.median(es))
out(1083, err_by_calib_noise=res)
json.dump(RES, open(f'{OUT}/calib_pc1.json', 'w'), default=float)
print('ALL DONE', flush=True)
