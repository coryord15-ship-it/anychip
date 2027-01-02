#!/usr/bin/env python3
"""FP8-2000 session 9 (VM side): analysis of the fp8cap3 prompt-class captures.
Files in ../cap9/: cap9_qwen4_<class>.bin/.stats.json/.stream.bin (+ .toks.json)
and references act2_qwen4.bin (prose), act2_qwen4_code.bin (code).
Covers INPUT 927/928/929, CALIB 1035/1036/1065/1086, MOE 1382/1398/1399/
1409/1410/1416/1432. Writes cap9_results.json."""
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json, math, re, struct
import numpy as np
import types as _t
_fp8mod = _t.ModuleType('fp8bulk_embed')
exec('"""Vectorised numpy FP8 quantiser mirroring harness/fp8ref.py semantics exactly.\nBuild a magnitude table (values as float64 - all FP8 values are exactly\nrepresentable in float64) and quantise with RNE + fp8ref\'s top-of-range rules."""\nimport numpy as np\n\ndef build_table(ebits, mbits, bias, specials):\n    """Returns (vals float64[K], codes uint8[K]) ascending magnitudes, sign bit 0."""\n    emax_field = (1 << ebits) - 1\n    vals, codes = [], []\n    for c in range(128):\n        e = (c >> mbits) & emax_field\n        m = c & ((1 << mbits) - 1)\n        if e == emax_field:\n            if specials == \'ieee\':\n                continue  # inf/nan not in magnitude table\n            else:\n                if m == (1 << mbits) - 1:\n                    continue  # fn nan\n                v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)\n        elif e == 0:\n            v = (m / (1 << mbits)) * 2.0 ** (1 - bias)\n        else:\n            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)\n        vals.append(v); codes.append(c)\n    return np.array(vals), np.array(codes, dtype=np.uint8)\n\nclass BulkFP8:\n    def __init__(self, name, ebits, mbits, bias, specials):\n        self.name, self.mbits, self.specials = name, mbits, specials\n        self.vals, self.codes = build_table(ebits, mbits, bias, specials)\n        self.max_finite = self.vals[-1]\n        self.top_step = self.vals[-1] - self.vals[-2]\n        self.top_mid = self.vals[-1] + self.top_step / 2\n        self.top_mantissa = int(self.codes[-1]) & ((1 << mbits) - 1)\n        self.inf_code = ((1 << ebits) - 1) << mbits\n\n    def quantize_mag(self, x):\n        """x: float64 array >= 0. Returns (codes uint8 (sign0), dequant float64, kind uint8)\n        kind: 0 finite, 1 inf (ieee overflow)."""\n        v, c = self.vals, self.codes\n        idx = np.searchsorted(v, x, side=\'left\')\n        idx_c = np.minimum(idx, len(v) - 1)\n        exact = (idx < len(v)) & (v[idx_c] == x)\n        # bracket for non-exact, non-overflow\n        hi_i = np.minimum(idx, len(v) - 1)\n        lo_i = np.maximum(idx - 1, 0)\n        d_lo = x - v[lo_i]\n        d_hi = v[hi_i] - x\n        choose_hi = d_hi < d_lo\n        tie = d_lo == d_hi\n        lo_mantissa = (c[lo_i] & ((1 << self.mbits) - 1))\n        choose_hi = choose_hi | (tie & ((lo_mantissa % 2) == 1))\n        pick = np.where(choose_hi, hi_i, lo_i)\n        codes = c[pick].copy()\n        deq = v[pick].copy()\n        kind = np.zeros(x.shape, dtype=np.uint8)\n        # overflow region: x > max_finite handled by bracket vs top rule\n        over = x > self.max_finite\n        if np.any(over):\n            xo = x[over]\n            sat = xo < self.top_mid\n            tie_top = xo == self.top_mid\n            if self.specials == \'ieee\':\n                # below mid -> max finite; at mid -> max finite if top mantissa even else inf;\n                # above mid -> inf\n                # fp8ref semantics: a top-midpoint tie lands on max finite for BOTH\n                # parities (its \'overflow-tie\' kind still returns the max code);\n                # only strictly-above-midpoint overflows to Inf.\n                is_inf = xo > self.top_mid\n                co = np.where(is_inf, self.inf_code, int(c[-1])).astype(np.uint8)\n                do = np.where(is_inf, np.inf, self.max_finite)\n                ko = is_inf.astype(np.uint8)\n            else:\n                co = np.full(xo.shape, int(c[-1]), dtype=np.uint8)\n                do = np.full(xo.shape, self.max_finite)\n                ko = np.zeros(xo.shape, dtype=np.uint8)\n            codes[over] = co; deq[over] = do; kind[over] = ko\n        codes = np.where(exact, c[idx_c], codes)\n        deq = np.where(exact, v[idx_c], deq)\n        return codes, deq, kind\n\n    def quantize(self, x):\n        """Signed float64 array -> (byte codes uint8, dequant float64, kind uint8)."""\n        sign = (x < 0) | ((x == 0) & np.signbit(x))\n        codes, deq, kind = self.quantize_mag(np.abs(x))\n        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)\n        deq = np.where(sign, -deq, deq)\n        # negative zero input: fp8ref returns code 0 for x==0 regardless of sign\n        codes = np.where(x == 0, 0, codes)\n        deq = np.where(x == 0, 0.0, deq)\n        return codes, deq, kind\n\nE4M3FN_B = BulkFP8(\'E4M3FN\', 4, 3, 7, \'fn\')\nE4M3STD_B = BulkFP8(\'E4M3-STD\', 4, 3, 7, \'ieee\')\nE5M2_B = BulkFP8(\'E5M2\', 5, 2, 15, \'ieee\')\n', _fp8mod.__dict__)
BulkFP8 = _fp8mod.BulkFP8

E4M3FN = BulkFP8('E4M3FN', 4, 3, 7, 'fn')
E5M2 = BulkFP8('E5M2', 5, 2, 15, 'ieee')
D = os.path.expanduser('~/fp8-2000-run-out')
RES = {}
def hb(m): print(m, flush=True)

def grade(fmt, x):
    xf = np.asarray(x, dtype=np.float64)
    codes, deq, kind = fmt.quantize(xf)
    finite = kind == 0
    denom = float((xf**2).sum())
    if denom == 0: return 0.0, 0.0
    deqc = np.where(finite, deq, np.sign(xf)*fmt.max_finite)
    relc = math.sqrt(float(((deqc-xf)**2).sum())/denom)
    return relc, float((~finite).mean())

def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            arr = np.frombuffer(f.read(4*nr), dtype=np.float32).copy()
            entries[name] = arr
    return entries

def pool_all(entries, cap=2_000_000, seed=7):
    parts = [a for a in entries.values() if a.size]
    if not parts: return np.zeros(0)
    x = np.concatenate(parts)
    if x.size > cap:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(x.size, cap, replace=False)]
    return x

CLASSES = {}
for cls, fn in (('prose', 'act2_qwen4.bin'), ('code', 'act2_qwen4_code.bin')):
    p = f'{D}/{fn}'
    if os.path.exists(p): CLASSES[cls] = load_bin(p)
for fn in sorted(os.listdir(D)):
    if fn.startswith('cap9_qwen4_') and fn.endswith('.bin') and 'stream' not in fn:
        cls = fn[len('cap9_qwen4_'):-4]
        CLASSES[cls] = load_bin(f'{D}/{fn}')
hb(f'classes loaded: { {k: len(v) for k, v in CLASSES.items()} }')

# ---------- INPUT: per-class activation error + amax spread ----------
inp = {}
for cls, ent in CLASSES.items():
    x = pool_all(ent)
    if x.size == 0: continue
    e4, ov4 = grade(E4M3FN, x); e5, ov5 = grade(E5M2, x)
    # amax spread: per-tensor log2(amax / p999)
    spreads = []
    for a in ent.values():
        if a.size > 100:
            aa = np.abs(a.astype(np.float64))
            p999 = np.quantile(aa, 0.999)
            if p999 > 0: spreads.append(math.log2(aa.max()/p999))
    inp[cls] = {'e4m3': round(e4, 4), 'e5m2': round(e5, 4), 'ov_e4m3': round(ov4, 5),
                'amax_spread_med': round(float(np.median(spreads)), 2) if spreads else None,
                'n_tensors': len(ent)}
    hb(f'INPUT {cls}: {inp[cls]}')
RES['input'] = inp

# ---------- CALIB: per-tensor static scales fitted on one class, applied to another ----------
def fit_scales(ent):
    return {k: (float(np.abs(a.astype(np.float64)).max())/448.0 if a.size else 1.0) for k, a in ent.items()}
def scaled_err(ent, scales, fmt=E4M3FN):
    num = 0.0; den = 0.0
    for k, a in ent.items():
        s = scales.get(k)
        if s is None or s <= 0 or a.size == 0: continue
        xf = a.astype(np.float64)
        codes, deq, kind = fmt.quantize(np.clip(xf/s, -fmt.max_finite, fmt.max_finite))
        q = deq*s
        num += float(((xf-q)**2).sum()); den += float((xf**2).sum())
    return math.sqrt(num/max(den, 1e-30))
cal = {}
if all(c in CLASSES for c in ('math', 'prose', 'code')):
    for fit in ('math', 'prose', 'code', 'gen'):
        if fit not in CLASSES: continue
        sc = fit_scales(CLASSES[fit])
        cal[fit] = {tgt: round(scaled_err(CLASSES[tgt], sc), 4) for tgt in ('prose', 'code', 'math', 'gen') if tgt in CLASSES}
        hb(f'CALIB fit {fit}: {cal[fit]}')
RES['calib_matrix'] = cal
# 1036: english error vs non-english share of calibration (amax over mixed reservoirs)
lang_classes = [c for c in CLASSES if c.startswith('lang')]
if 'prose' in CLASSES and lang_classes:
    rows = {}
    rng = np.random.default_rng(3)
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        mixed = {}
        for k in CLASSES['prose']:
            parts = []
            a = CLASSES['prose'][k]
            take_p = int(a.size*(1-share))
            if take_p: parts.append(a[rng.choice(a.size, take_p, replace=False)])
            for lc in lang_classes:
                if k in CLASSES[lc]:
                    b = CLASSES[lc][k]
                    take_l = int(b.size*share/len(lang_classes))
                    if take_l: parts.append(b[rng.choice(b.size, take_l, replace=False)])
            if parts: mixed[k] = np.concatenate(parts)
        sc = fit_scales(mixed)
        rows[str(share)] = round(scaled_err(CLASSES['prose'], sc), 4)
        hb(f'CALIB 1036 share {share}: prose err {rows[str(share)]}')
    RES['calib_1036'] = rows
    # 1065: per-language error, matched mix (all languages pooled) vs uniform(=same pool here is uniform;
    # matched = deployment-weighted: english-heavy pool 70/30) -- compare per-language errors
    uni = {}
    for lc in lang_classes:
        for k, a in CLASSES[lc].items():
            uni.setdefault(k, []).append(a)
    uni = {k: np.concatenate(v) for k, v in uni.items()}
    sc_uni = fit_scales(uni)
    matched = {}
    for k in uni:
        parts = [uni[k]]
        if 'prose' in CLASSES and k in CLASSES['prose']:
            parts.append(CLASSES['prose'][k]); parts.append(CLASSES['prose'][k])
        matched[k] = np.concatenate(parts)
    sc_mat = fit_scales(matched)
    RES['calib_1065'] = {lc: {'uniform': round(scaled_err(CLASSES[lc], sc_uni), 4),
                              'matched_en70': round(scaled_err(CLASSES[lc], sc_mat), 4)} for lc in lang_classes}
    hb(f"CALIB 1065: {RES['calib_1065']}")

# ---------- MOE stream analysis ----------
def load_stream(path):
    recs = []
    with open(path, 'rb') as f:
        data = f.read()
    off = 0; N = len(data)
    while off < N:
        nl = struct.unpack_from('<H', data, off)[0]; off += 2
        name = data[off:off+nl].decode(); off += nl
        ne0, ne1, total = struct.unpack_from('<III', data, off); off += 12
        vals = np.frombuffer(data[off:off+4*total], dtype=np.float32).copy(); off += 4*total
        recs.append((name, ne0, ne1, vals))
    return recs
SUFFIX = re.compile(r'\s*\((view|permuted|reshaped|transposed)\)\s*$')
def layer_of(name):
    n = name
    while SUFFIX.search(n): n = SUFFIX.sub('', n)
    m = re.match(r'^(.*)-(\d+)$', n)
    return int(m.group(2)) if m else -1
def topk_set(row, k=8):
    return set(np.argpartition(-row, k)[:k].tolist())
def stream_stats(path):
    recs = load_stream(path)
    per_layer = {}
    expert_flips = None; expert_rows = None; expert_rows_q = None
    skipped = {}
    for name, ne0, ne1, vals in recs:
        if 'moe' not in name or ne1 < 2: continue
        if ne0 != 256 or 'logits' not in name or vals.size != ne0*ne1:
            skipped[name] = skipped.get(name, 0) + 1
            continue
        lay = layer_of(name)
        rows = vals.reshape(ne1, ne0).astype(np.float64)
        if expert_flips is None:
            expert_flips = np.zeros(ne0); expert_rows = np.zeros(ne0); expert_rows_q = np.zeros(ne0)
        flips = 0; tot = 0
        eb = []; ea = []
        for r in rows:
            s = np.abs(r).max()/448.0
            if s == 0: s = 1.0
            codes, deq, kind = E4M3FN.quantize(np.clip(r/s, -448, 448))
            rq = deq*s
            a = topk_set(r); b = topk_set(rq)
            if a != b:
                flips += 1
                for e in (a ^ b): expert_flips[e] += 1
            for e in a: expert_rows[e] += 1
            for e in b: expert_rows_q[e] += 1
            tot += 1
            p = np.exp(r - r.max()); p /= p.sum()
            eb.append(-(p*np.log(p + 1e-12)).sum())
            p2 = np.exp(rq - rq.max()); p2 /= p2.sum()
            ea.append(-(p2*np.log(p2 + 1e-12)).sum())
        d = per_layer.setdefault(lay, {'flips': 0, 'rows': 0, 'eb': [], 'ea': []})
        d['flips'] += flips; d['rows'] += tot; d['eb'].extend(eb); d['ea'].extend(ea)
    if skipped: hb(f'stream skipped non-router records: {skipped}')
    return per_layer, expert_flips, expert_rows, expert_rows_q
moe = {}
streams = {}
for fn in sorted(os.listdir(D)):
    if fn.startswith('cap9_qwen4_') and fn.endswith('.stream.bin'):
        cls = fn[len('cap9_qwen4_'):-len('.stream.bin')]
        try:
            streams[cls] = stream_stats(f'{D}/{fn}')
            pl = streams[cls][0]
            tot_f = sum(v['flips'] for v in pl.values()); tot_r = sum(v['rows'] for v in pl.values())
            moe[cls] = {'flip_rate': round(tot_f/max(tot_r, 1), 4), 'rows': tot_r,
                        'per_layer': {str(k): round(v['flips']/max(v['rows'], 1), 4) for k, v in sorted(pl.items())},
                        'entropy_bf16': round(float(np.mean([x for v in pl.values() for x in v['eb']])), 3) if pl else None,
                        'entropy_fp8': round(float(np.mean([x for v in pl.values() for x in v['ea']])), 3) if pl else None}
            hb(f'MOE {cls}: flip {moe[cls]["flip_rate"]} rows {tot_r}')
        except Exception as e:
            moe[cls] = {'err': str(e)}
            hb(f'MOE {cls} ERR {e}')
RES['moe'] = moe
# 1432: rank correlation of per-expert damage across corpora; 1409: code vs general expert damage
def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])
have = {c: s for c, s in streams.items() if s[1] is not None}
if len(have) >= 2:
    cs = list(have)
    RES['moe_1432'] = {}
    for i in range(len(cs)):
        for j in range(i+1, len(cs)):
            RES['moe_1432'][f'{cs[i]}_vs_{cs[j]}'] = round(spearman(have[cs[i]][1], have[cs[j]][1]), 3)
    hb(f"MOE 1432: {RES['moe_1432']}")
if 'code' in have:
    gen_rows = None; gen_flips = None
    for c, s in have.items():
        if c == 'code': continue
        gen_rows = s[2] if gen_rows is None else gen_rows + s[2]
        gen_flips = s[1] if gen_flips is None else gen_flips + s[1]
    cf, cr = have['code'][1], have['code'][2]
    share = cr/np.maximum(cr + gen_rows, 1)
    dmg_code = cf/np.maximum(cr, 1)
    dmg_gen = gen_flips/np.maximum(gen_rows, 1)
    hi = share > np.quantile(share, 0.75); lo = share < np.quantile(share, 0.25)
    RES['moe_1409'] = {'code_heavy_experts_damage': round(float(dmg_code[hi].mean()), 4),
                        'general_heavy_experts_damage': round(float(dmg_code[lo].mean()), 4),
                        'note': 'damage = flip-involvements per routed row, on the code capture, split by expert code-share quartile'}
    hb(f"MOE 1409: {RES['moe_1409']}")
# 1399: expert token-cluster purity (dominant-class share of an expert's rows), bf16 vs fp8 routing
if len(have) >= 2:
    ne = len(next(iter(have.values()))[2])
    Rb = np.zeros((len(have), ne)); Rq = np.zeros((len(have), ne))
    for i, (c, s) in enumerate(have.items()):
        Rb[i] = s[2]; Rq[i] = s[3]
    def purity(R):
        tot = R.sum(0)
        m = tot > 0
        return float((R.max(0)[m]/tot[m]).mean())
    RES['moe_1399'] = {'purity_bf16': round(purity(Rb), 4), 'purity_fp8': round(purity(Rq), 4)}
    hb(f"MOE 1399: {RES['moe_1399']}")
with open(os.path.expanduser('~/fp8-2000-run-out/cap9_results.json'), 'w') as f:
    json.dump(RES, f, indent=1, default=str)
hb('DONE cap9 analysis')
