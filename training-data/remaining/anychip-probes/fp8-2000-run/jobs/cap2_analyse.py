#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 4: analysis of the fp8cap2 per-phase captures.
Settles SCALE #152 (phase granularity), #153 (scale drift over generation),
#211 (prev-token amax), #235 (single-token vs batch), #234 (text->code shift),
#236 (cross-prompt scale reuse). Metric: campaign grade() - clamped relRMS
with clip share reported (session-3 discipline). Quantiser: fp8bulk copied
verbatim from the VM harness and verified in-job against the 1,510-value
fp8ref test vectors before any grading."""
import json, math, re, struct, time, zlib, base64
import numpy as np
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)

# ---------------- fp8bulk (verbatim copy of harness/fp8bulk.py) ----------------
def build_table(ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(128):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee':
                continue
            else:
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
        self.top_mantissa = int(self.codes[-1]) & ((1 << mbits) - 1)
        self.inf_code = ((1 << ebits) - 1) << mbits

    def quantize_mag(self, x):
        v, c = self.vals, self.codes
        idx = np.searchsorted(v, x, side='left')
        idx_c = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idx_c] == x)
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
        over = x > self.max_finite
        if np.any(over):
            xo = x[over]
            if self.specials == 'ieee':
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
        sign = (x < 0) | ((x == 0) & np.signbit(x))
        codes, deq, kind = self.quantize_mag(np.abs(x))
        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)
        deq = np.where(sign, -deq, deq)
        codes = np.where(x == 0, 0, codes)
        deq = np.where(x == 0, 0.0, deq)
        return codes, deq, kind

E4M3FN = BulkFP8('E4M3FN', 4, 3, 7, 'fn')
E5M2 = BulkFP8('E5M2', 5, 2, 15, 'ieee')

# ---------------- self-check against fp8ref test vectors ----------------
TV = json.loads(zlib.decompress(base64.b64decode("TRAINING_PAYLOAD payloads/1a8d758805be11e8.b64.txt")))
xs = np.array(TV['x'], dtype=np.float64)
bad = 0
for key, fmt in (('e4m3fn', E4M3FN), ('e5m2', E5M2)):
    codes, _, _ = fmt.quantize(xs)
    bad += int((codes != np.array(TV[key], dtype=np.uint8)).sum())
print(f'testvec self-check: {bad} mismatches over {len(xs)}x2', flush=True)
assert bad == 0, 'quantiser self-check FAILED'
hb('quantiser verified')

# ---------------- grading helpers (campaign grade + scaled/block variants) ----------------
def grade(fmt, x):
    """Campaign grade(): (relRMS_finite, overflow_share, clamped_relRMS, exact_frac), unscaled."""
    xf = np.asarray(x, dtype=np.float64)
    codes, deq, kind = fmt.quantize(xf)
    err = deq - xf
    finite = kind == 0
    denom = float((xf ** 2).sum())
    rel = math.sqrt(float((err[finite] ** 2).sum()) / denom) if denom > 0 else 0.0
    deqc = np.where(finite, deq, np.sign(xf) * fmt.max_finite)
    relc = math.sqrt(float(((deqc - xf) ** 2).sum()) / denom) if denom > 0 else 0.0
    return rel, float((~finite).mean()), relc, float((err == 0).mean())

def qerr(fmt, x, scale):
    """Clamped relRMS of x quantised with a given per-tensor scale, + clip share
    (fraction of values whose |x| exceeds scale*max_finite, i.e. saturate)."""
    xf = np.asarray(x, dtype=np.float64)
    if scale <= 0 or not np.isfinite(scale):
        scale = 1.0
    codes, deq, kind = fmt.quantize(xf / scale)
    deq = deq * scale
    deqc = np.where(kind == 0, deq, np.sign(xf) * fmt.max_finite * scale)
    denom = float((xf ** 2).sum())
    relc = math.sqrt(float(((deqc - xf) ** 2).sum()) / denom) if denom > 0 else 0.0
    clip = float((np.abs(xf) > scale * fmt.max_finite).mean())
    return relc, clip

def qerr_block(fmt, x, B):
    """Clamped relRMS with flat per-block amax scales (block = B consecutive values)."""
    xf = np.asarray(x, dtype=np.float64).ravel()
    n = (xf.size // B) * B
    if n == 0:
        return 0.0, 0.0
    xb = xf[:n].reshape(-1, B)
    amax = np.abs(xb).max(axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / fmt.max_finite, 1.0)
    codes, deq, kind = fmt.quantize(xb / scale)
    deq = deq * scale
    deqc = np.where(kind == 0, deq, np.sign(xb) * fmt.max_finite * scale)
    denom = float((xb ** 2).sum())
    relc = math.sqrt(float(((deqc - xb) ** 2).sum()) / denom) if denom > 0 else 0.0
    return relc, 0.0

def amax_scale(fmt, x):
    a = float(np.abs(np.asarray(x, dtype=np.float64)).max()) if len(x) else 0.0
    return a / fmt.max_finite if a > 0 else 1.0

# ---------------- reservoir loading / class pooling ----------------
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

SUFFIX = re.compile(r'\s*\((view|permuted|reshaped|transposed)\)\s*$')
def parse_name(name):
    n = name
    while SUFFIX.search(n):
        n = SUFFIX.sub('', n)
    m = re.match(r'^(.*)-(\d+)$', n)
    if m:
        return m.group(1), int(m.group(2))
    return n, None

def group_key(base_name):
    m = re.match(r'^cache_([kv])_l\d+$', base_name)
    if m:
        return 'cache_' + m.group(1)
    b, _ = parse_name(base_name)
    return b

def split_entries(entries):
    """{group: {'P': [arrs], 'D': [arrs], 'W': {w: [arrs]}}} and per-(base,layer) P pools."""
    groups = {}
    layered = {}
    for key, arr in entries.items():
        if '|' not in key:
            continue
        base, tag = key.rsplit('|', 1)
        g = group_key(base)
        slot = groups.setdefault(g, {'P': [], 'D': [], 'W': {}})
        if tag == 'P':
            slot['P'].append(arr)
            b, lay = parse_name(base)
            layered.setdefault((b, lay), []).append(arr)
        elif tag == 'D':
            slot['D'].append(arr)
        elif tag.startswith('W'):
            slot['W'].setdefault(int(tag[1:]), []).append(arr)
    return groups, layered

def pool(arrs, cap=4_000_000, seed=7):
    if not arrs:
        return np.zeros(0, dtype=np.float32)
    x = np.concatenate(arrs)
    if x.size > cap:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(x.size, cap, replace=False)]
    return x

OUT = os.path.expanduser('~/fp8-2000-run-out')
R = {}

def load_model(tag, fn):
    p = f'{OUT}/{fn}'
    if not os.path.exists(p):
        print(f'MISSING {p}', flush=True)
        return None
    e = load_bin(p)
    hb(f'{tag}: {len(e)} entries')
    return e

QW = load_model('qwen4', 'act2_qwen4.bin')
GL = load_model('glimmer_base', 'act2_glimmer_base.bin')
QC = load_model('qwen4_code', 'act2_qwen4_code.bin')
QA = load_model('qwen4_adv', 'act2_qwen4_adv.bin')

GRANS = [('tensor', None), ('b128', 128), ('b64', 64), ('b32', 32), ('b16', 16)]
def gran_curve(fmt, x):
    out = {}
    s = amax_scale(fmt, x)
    out['tensor'] = qerr(fmt, x, s)
    for nm, B in GRANS[1:]:
        out[nm] = qerr_block(fmt, x, B)
    return out

def needed(curve):
    """Coarsest granularity within 5% of block-16 clamped relRMS."""
    ref = curve['b16'][0]
    for nm, _ in GRANS:
        if curve[nm][0] <= 1.05 * ref:
            return nm
    return 'b16'

# ---------------- #152: granularity per phase ----------------
hb('#152 start')
r152 = {}
for tag, E in (('qwen4', QW), ('glimmer_base', GL)):
    if E is None:
        continue
    groups, _ = split_entries(E)
    per = {}
    for g, slot in sorted(groups.items()):
        xp = pool(slot['P']); xd = pool(slot['D'])
        if xp.size < 20000 or xd.size < 20000:
            continue
        cp = gran_curve(E4M3FN, xp); cd = gran_curve(E4M3FN, xd)
        per[g] = {'nP': int(xp.size), 'nD': int(xd.size),
                  'P': {k: [round(v[0], 6), round(v[1], 6)] for k, v in cp.items()},
                  'D': {k: [round(v[0], 6), round(v[1], 6)] for k, v in cd.items()},
                  'neededP': needed(cp), 'neededD': needed(cd)}
    # aggregate over all groups
    allP = pool([a for s in groups.values() for a in s['P']])
    allD = pool([a for s in groups.values() for a in s['D']])
    agg = {}
    if allP.size and allD.size:
        cp = gran_curve(E4M3FN, allP); cd = gran_curve(E4M3FN, allD)
        agg = {'P': {k: [round(v[0], 6), round(v[1], 6)] for k, v in cp.items()},
               'D': {k: [round(v[0], 6), round(v[1], 6)] for k, v in cd.items()},
               'neededP': needed(cp), 'neededD': needed(cd)}
    r152[tag] = {'classes': per, 'aggregate': agg}
    print(f'#152 {tag}: {len(per)} classes; aggregate needed P={agg.get("neededP")} D={agg.get("neededD")}', flush=True)
R['152'] = r152
with open(f'{OUT}/cap2_analysis.json', 'w') as _f:
    json.dump(R, _f, indent=1)
hb('checkpoint 152')

# ---------------- #153: drift over generation ----------------
hb('#153 start')
r153 = {}
PREFILL = {'qwen4': None, 'glimmer_base': None}  # filled from stats if present
for tag, E, sfn in (('qwen4', QW, 'act2_qwen4.series.json'), ('glimmer_base', GL, 'act2_glimmer_base.series.json')):
    if E is None:
        continue
    groups, _ = split_entries(E)
    out = {}
    for g, slot in sorted(groups.items()):
        wins = slot['W']
        if len(wins) < 8:
            continue
        x0 = pool(wins.get(0, []))
        if x0.size < 5000:
            continue
        s_fixed = amax_scale(E4M3FN, x0)
        rows = []
        for w in range(8):
            xw = pool(wins.get(w, []))
            if xw.size < 5000:
                rows.append(None); continue
            ef, cf = qerr(E4M3FN, xw, amax_scale(E4M3FN, xw))
            ex, cx = qerr(E4M3FN, xw, s_fixed)
            rows.append({'w': w, 'n': int(xw.size), 'amax': round(float(np.abs(xw).max()), 5),
                         'err_fresh': round(ef, 6), 'err_fixed': round(ex, 6),
                         'clip_fixed': round(cx, 6), 'ratio': round(ex / ef, 4) if ef > 0 else None})
        breach = None
        for row in rows:
            if row and row['ratio'] is not None and row['ratio'] > 1.25:
                breach = row['w']; break
        out[g] = {'windows': rows, 'breach_window_1.25x': breach}
    # series: cache amax drift
    spath = f'{OUT}/{sfn}'
    sdrift = {}
    if os.path.exists(spath):
        S = json.load(open(spath))
        for nm, sd in S.items():
            if re.match(r'^cache_[kv]_l\d+$', nm) and len(sd['amax']) >= 32:
                a = np.array(sd['amax'], dtype=np.float64)
                a0 = a[0] if a[0] > 0 else np.nan
                sdrift[nm] = {'amax0': round(float(a[0]), 5), 'amax_max': round(float(a.max()), 5),
                              'amax_last': round(float(a[-1]), 5),
                              'growth': round(float(a.max() / a0), 4) if a0 == a0 and a0 > 0 else None,
                              'steps': len(a)}
        if sdrift:
            gs = [v['growth'] for v in sdrift.values() if v['growth'] is not None]
            out['_series_cache_summary'] = {'layers': len(sdrift),
                                            'growth_median': round(float(np.median(gs)), 4) if gs else None,
                                            'growth_max': round(float(np.max(gs)), 4) if gs else None}
    r153[tag] = out
    bc = {g: v['breach_window_1.25x'] for g, v in out.items() if isinstance(v, dict) and 'breach_window_1.25x' in v}
    print(f'#153 {tag}: breach windows {bc}; series {out.get("_series_cache_summary")}', flush=True)
R['153'] = r153
with open(f'{OUT}/cap2_analysis.json', 'w') as _f:
    json.dump(R, _f, indent=1)
hb('checkpoint 153')

# ---------------- #211: prev-token amax (from qwen4 + glimmer series) ----------------
hb('#211 start')
r211 = {}
for tag, sfn in (('qwen4', 'act2_qwen4.series.json'), ('glimmer_base', 'act2_glimmer_base.series.json')):
    spath = f'{OUT}/{sfn}'
    if not os.path.exists(spath):
        continue
    S = json.load(open(spath))
    per_lag = {1: [], 4: [], 16: [], 32: []}
    used = 0
    for nm, sd in S.items():
        a = np.array(sd['amax'], dtype=np.float64)
        if len(a) < 64 or a.max() <= 0:
            continue
        used += 1
        for lag, acc in per_lag.items():
            est = a[:-lag]; cur = a[lag:]
            ok = cur > 0
            if ok.sum() > 16:
                acc.extend((np.abs(est[ok] - cur[ok]) / cur[ok]).tolist())
    r211[tag] = {'tensors': used,
                 'lag_rel_err': {str(k): {'median': round(float(np.median(v)), 5),
                                          'p95': round(float(np.percentile(v, 95)), 5)} if v else None
                                 for k, v in per_lag.items()}}
    print(f'#211 {tag}: {r211[tag]}', flush=True)
R['211'] = r211
with open(f'{OUT}/cap2_analysis.json', 'w') as _f:
    json.dump(R, _f, indent=1)
hb('checkpoint 211')

# ---------------- #235: single token (decode) vs batch (prefill) scale ----------------
hb('#235 start')
r235 = {}
for tag, E in (('qwen4', QW), ('glimmer_base', GL)):
    if E is None:
        continue
    groups, _ = split_entries(E)
    per = {}
    for g, slot in sorted(groups.items()):
        xp = pool(slot['P']); xd = pool(slot['D'])
        if xp.size < 20000 or xd.size < 20000:
            continue
        sP = amax_scale(E4M3FN, xp); sD = amax_scale(E4M3FN, xd)
        e_own, _ = qerr(E4M3FN, xd, sD)
        e_batch, c_batch = qerr(E4M3FN, xd, sP)
        per[g] = {'err_own': round(e_own, 6), 'err_batch_scale': round(e_batch, 6),
                  'ratio': round(e_batch / e_own, 4) if e_own > 0 else None,
                  'clip_batch': round(c_batch, 6)}
    r235[tag] = per
    print(f'#235 {tag}: {len(per)} classes', flush=True)
R['235'] = r235
with open(f'{OUT}/cap2_analysis.json', 'w') as _f:
    json.dump(R, _f, indent=1)
hb('checkpoint 235')

# ---------------- #234: text (mixed) -> code shift, Qwen4 ----------------
hb('#234 start')
r234 = {}
if QW is not None and QC is not None:
    gm, _ = split_entries(QW)
    gc, _ = split_entries(QC)
    per = {}
    for g in sorted(set(gm) & set(gc)):
        xm = pool(gm[g]['P']); xc = pool(gc[g]['P'])
        if xm.size < 20000 or xc.size < 20000:
            continue
        am = float(np.abs(xm).max()); ac = float(np.abs(xc).max())
        e_c_own, _ = qerr(E4M3FN, xc, amax_scale(E4M3FN, xc))
        e_c_mixed, cl = qerr(E4M3FN, xc, amax_scale(E4M3FN, xm))
        e_m_own, _ = qerr(E4M3FN, xm, amax_scale(E4M3FN, xm))
        e_m_code, _ = qerr(E4M3FN, xm, amax_scale(E4M3FN, xc))
        per[g] = {'amax_mixed': round(am, 4), 'amax_code': round(ac, 4),
                  'amax_ratio': round(ac / am, 4) if am > 0 else None,
                  'code_err_own': round(e_c_own, 6), 'code_err_mixed_scale': round(e_c_mixed, 6),
                  'mixed_err_own': round(e_m_own, 6), 'mixed_err_code_scale': round(e_m_code, 6),
                  'clip_code_under_mixed': round(cl, 6)}
    # per-layer norm amax ratios
    _, lay_m = split_entries(QW)
    _, lay_c = split_entries(QC)
    lay = {}
    for (b, L), arrs in sorted(lay_m.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1])):
        if L is None or (b, L) not in lay_c:
            continue
        if 'norm' not in b:
            continue
        xm = pool(arrs); xc = pool(lay_c[(b, L)])
        if xm.size < 2000 or xc.size < 2000:
            continue
        lay[f'{b}-{L}'] = round(float(np.abs(xc).max()) / float(np.abs(xm).max()), 4)
    r234 = {'classes': per, 'norm_layer_amax_ratio_code_over_mixed': lay}
    print(f'#234: {len(per)} classes, {len(lay)} norm layers', flush=True)
R['234'] = r234
with open(f'{OUT}/cap2_analysis.json', 'w') as _f:
    json.dump(R, _f, indent=1)
hb('checkpoint 234')

# ---------------- #236: worst-case cross-prompt scale reuse, Qwen4 ----------------
hb('#236 start')
r236 = {}
prompts = {}
for tag, E in (('mixed', QW), ('code', QC), ('adv', QA)):
    if E is not None:
        g, _ = split_entries(E)
        prompts[tag] = g
pairs = {}
worst = None
for a in prompts:
    for b in prompts:
        if a == b:
            continue
        rows = {}
        for g in sorted(set(prompts[a]) & set(prompts[b])):
            xa = pool(prompts[a][g]['P']); xb = pool(prompts[b][g]['P'])
            if xa.size < 20000 or xb.size < 20000:
                continue
            e_own, _ = qerr(E4M3FN, xb, amax_scale(E4M3FN, xb))
            e_fgn, cl = qerr(E4M3FN, xb, amax_scale(E4M3FN, xa))
            rows[g] = {'err_own': round(e_own, 6), 'err_foreign': round(e_fgn, 6),
                       'ratio': round(e_fgn / e_own, 4) if e_own > 0 else None,
                       'clip': round(cl, 6)}
            if e_own > 0 and (worst is None or e_fgn / e_own > worst['ratio']):
                worst = {'calib': a, 'deploy': b, 'class': g, 'ratio': round(e_fgn / e_own, 4),
                         'err_own': round(e_own, 6), 'err_foreign': round(e_fgn, 6), 'clip': round(cl, 6)}
        pairs[f'{a}->{b}'] = rows
r236 = {'pairs': pairs, 'worst': worst}
print(f'#236 worst: {worst}', flush=True)
R['236'] = r236
with open(f'{OUT}/cap2_analysis.json', 'w') as _f:
    json.dump(R, _f, indent=1)
hb('checkpoint 236')

with open(f'{OUT}/cap2_analysis.json', 'w') as f:
    json.dump(R, f, indent=1)
hb('cap2_analysis.json written')
print('ANALYSIS DONE', flush=True)
