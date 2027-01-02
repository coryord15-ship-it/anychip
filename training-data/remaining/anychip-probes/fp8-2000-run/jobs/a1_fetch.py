#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""A1 fetch + verification recomputes: (a) print stored verdict lines for #5/#10/#15/#19/#28;
(b) #15 masses and #19 decile map (were print-only); (c) #62/#63 re-ranked on CLAMPED relRMS
with overflow shares (the finite-only grade can hide overflow); (d) #66 per-octave table;
(e) #43 at 8 decimals; (f) #89 on clean named classes; (g) Qwen4 attn_qkv_mixed / cache
class diagnosis + #59 attn_full fix."""
import json, math, re, struct, time
import numpy as np
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')

R = json.load(open(f'{OUT}/a1_results.json'))
for k in ['5', '10', '15', '19', '28']:
    print(f'RESULT #{k}: {R.get(k)}', flush=True)

# --- quantiser (same fp8bulk copy, trimmed to what's needed) ---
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

def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            f.read(16)
            nr = struct.unpack('<I', f.read(4))[0]
            entries[name] = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
    return entries

SUFFIX = re.compile(r'\s*\((view|permuted|reshaped|transposed)\)\s*$')
def parse_name(name):
    n = name
    while SUFFIX.search(n):
        n = SUFFIX.sub('', n)
    m = re.match(r'^(.*)-(\d+)$', n)
    return (m.group(1), int(m.group(2))) if m else (n, None)

def class_map(entries):
    cm = {}
    for name, arr in entries.items():
        b, _ = parse_name(name)
        cm.setdefault(b, []).append((name, arr))
    return cm

def pool(cm, bases, cap=4_000_000, seed=7):
    parts = [arr for b in bases for _, arr in cm.get(b, [])]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    x = np.concatenate(parts)
    if x.size > cap:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(x.size, cap, replace=False)]
    return x

hb('loading')
QW = load_bin(f'{OUT}/act_qwen4.bin'); GL = load_bin(f'{OUT}/act_glimmer_base.bin')
QCM = class_map(QW); GCM = class_map(GL)

# (g) diagnosis: qkv / cache classes
for pat in ['qkv', 'cache_k', 'cache_v']:
    hits = [(b, len(v), sum(a.size for _, a in v)) for b, v in QCM.items() if pat in b]
    print(f'DIAG QW class ~{pat}: {hits}', flush=True)

QW_ACT_BASES = ['norm', 'hc_norm', 'l_last', 'final_output', 'linear_attn_out', 'attn_output',
    'ffn_moe_gate', 'ffn_moe_up', 'ffn_moe_swiglu', 'ffn_moe_down', 'ffn_moe_out', 'ffn_moe_weighted',
    'ffn_gate', 'ffn_up', 'ffn_swiglu', 'ffn_out', 'ffn_shexp', 'ffn_shexp_gated',
    'linear_attn_qkvz', 'linear_attn_qkv_mixed', 'attn_qkv_mixed', 'q_conv', 'k_conv', 'v_conv',
    'q_conv_predelta', 'k_conv_predelta', 'v_conv_predelta', 'conv_output_raw', 'conv_output_silu',
    'z', 'new_state', 'state_predelta', 'ple_embd', 'model.input_embed', 'result_norm']
GL_ACT_BASES = ['embd_norm', 'norm', 'attn_norm', 'Qcur', 'Qcur_normed', 'Qcur_rope', 'Kcur',
    'Kcur_normed', 'Kcur_rope', 'Vcur', 'attn_out', 'attn_gate_proj', 'attn_gate_sig', 'attn_gated',
    'attn_o_proj', 'attn_post_norm', 'ffn_inp', 'ffn_norm', 'ffn_gate', 'ffn_up', 'ffn_swiglu',
    'ffn_out', 'ffn_post_norm', 'l_out', 'result_norm']
QA = pool(QCM, QW_ACT_BASES); GA = pool(GCM, GL_ACT_BASES)
hb(f'pools QA {QA.size:,} GA {GA.size:,}')

# (b) #15 masses + #19 decile map
for tag, P in [('QW', QA), ('GL', GA)]:
    ax = np.abs(P.astype(np.float64)); ax = ax[ax > 0]
    med = np.median(ax); kmed = int(round(np.log2(med)))
    bk = 2.0 ** kmed
    mm = float(((ax >= bk / math.sqrt(2)) & (ax < bk * math.sqrt(2))).mean())
    best = max(((float(((ax >= 2.0 ** k / math.sqrt(2)) & (ax < 2.0 ** k * math.sqrt(2))).mean()), k) for k in range(-20, 12)))
    print(f'FIX #15 {tag}: median {med:.4g}; mass in octave around 2^{kmed} {mm:.3f}; heaviest octave 2^{best[1]} mass {best[0]:.3f}', flush=True)
ax = np.abs(QA.astype(np.float64))
qs = np.percentile(ax, np.arange(0, 101, 10))
print('FIX #19 deciles: ' + ' | '.join(
    f'd{d + 1} [{qs[d]:.3g},{qs[d + 1]:.3g}] e5m2 binades {int(np.floor(np.log2(max(qs[d], 1e-30))))}..{int(np.floor(np.log2(max(qs[d + 1], 1e-30))))}'
    for d in range(10)), flush=True)

# (c) #62/#63 clamped re-rank
TYPES_QW = {'embd': ['model.input_embed', 'ple_embd'], 'norm': ['norm', 'hc_norm'],
    'attn_linear': ['linear_attn_qkvz', 'linear_attn_qkv_mixed', 'q_conv', 'k_conv', 'v_conv', 'conv_output_silu', 'z', 'attn_output', 'linear_attn_out'],
    'attn_full': ['attn_qkv_mixed'], 'ffn': ['ffn_moe_gate', 'ffn_moe_up', 'ffn_moe_swiglu', 'ffn_moe_down', 'ffn_moe_out', 'ffn_gate', 'ffn_up', 'ffn_swiglu', 'ffn_out', 'ffn_shexp_gated'],
    'residual': ['l_last', 'final_output', 'hc_combine', 'hc_inject'], 'state': ['new_state', 'state_predelta'], 'result': ['result_norm']}
TYPES_GL = {'embd': ['embd_norm'], 'norm': ['attn_norm', 'ffn_norm', 'attn_post_norm', 'ffn_post_norm', 'norm'],
    'attn': ['Qcur', 'Qcur_normed', 'Qcur_rope', 'Kcur', 'Kcur_normed', 'Kcur_rope', 'Vcur', 'attn_out', 'attn_gated', 'attn_o_proj'],
    'ffn': ['ffn_inp', 'ffn_gate', 'ffn_up', 'ffn_swiglu', 'ffn_out'], 'residual': ['l_out', 'result_norm']}
for tag, CM, TYPES in [('QW', QCM, TYPES_QW), ('GL', GCM, TYPES_GL)]:
    for tname, bases in TYPES.items():
        P = pool(CM, bases, cap=1_500_000)
        if P.size == 0:
            print(f'FIX #62 {tag}/{tname}: EMPTY', flush=True); continue
        scored = []
        for f in CANDS:
            rel, ovf, relc, _ = grade(f, P)
            scored.append((relc, f.name, ovf, rel))
        scored.sort()
        s = '; '.join(f'{nm} cl {rc:.5f} (fin {rf:.5f}, ovf {o:.2%})' for rc, nm, o, rf in scored[:3])
        print(f'FIX #62 {tag}/{tname}: {s}', flush=True)
# #59 attn_full fix + #63 Qwen4 via cache classes
P = pool(QCM, ['attn_qkv_mixed'], cap=2_000_000)
if P.size:
    print(f'FIX #59 QW/attn_full: n={P.size:,} exact e5m2 {grade(E5M2, P)[3]:.3%} e4m3fn {grade(E4M3FN, P)[3]:.3%}', flush=True)
else:
    print('FIX #59 QW/attn_full: still empty', flush=True)
kbases = [b for b in QCM if re.match(r'^cache_k_l\d+$', b)]
vbases = [b for b in QCM if re.match(r'^cache_v_l\d+$', b)]
print(f'DIAG cache bases: K {len(kbases)} V {len(vbases)}', flush=True)
PK = pool(QCM, kbases, cap=1_500_000); PV = pool(QCM, vbases, cap=1_500_000)
if PK.size and PV.size:
    for nm, P in [('K', PK), ('V', PV)]:
        scored = sorted(((grade(f, P)[2], f.name, grade(f, P)[1]) for f in CANDS))
        print(f'FIX #63 QW cache-{nm}: n={P.size:,} best {scored[0][1]} cl {scored[0][0]:.5f} (ovf {scored[0][2]:.2%}); e4m3fn cl {grade(E4M3FN, P)[2]:.5f}; e5m2 cl {grade(E5M2, P)[2]:.5f}', flush=True)

# (d) #66 per-octave table
RES = pool(QCM, ['l_last'], cap=4_000_000)
ax = np.abs(RES.astype(np.float64)); xf = RES.astype(np.float64)
for fmt in [E4M3FN, E5M2]:
    codes, deq, kind = fmt.quantize(xf)
    err2 = (deq - xf) ** 2
    rows = []
    for k in range(-14, 8):
        m = (ax >= 2.0 ** k) & (ax < 2.0 ** (k + 1)) & (kind == 0)
        if m.sum() < 1000:
            continue
        loc = math.sqrt(float(err2[m].sum()) / float((ax[m] ** 2).sum()))
        dens = int(((fmt.vals >= 2.0 ** k) & (fmt.vals < 2.0 ** (k + 1))).sum())
        rows.append(f'2^{k}: dens {dens} loc {loc:.4f} n {int(m.sum()):,}')
    print(f'FIX #66 {fmt.name}: ' + ' | '.join(rows), flush=True)

# (e) #43 at 8 decimals
xf = QA.astype(np.float64)
codes, deq, kind = E5M2.quantize(xf)
deq_ftz = np.where((np.abs(deq) < 2.0 ** -14) & (deq != 0), 0.0, deq)
denom = float((xf ** 2).sum()); fin = kind == 0
r_base = math.sqrt(float(((deq[fin] - xf[fin]) ** 2).sum()) / denom)
r_ftz = math.sqrt(float(((deq_ftz[fin] - xf[fin]) ** 2).sum()) / denom)
print(f'FIX #43: base {r_base:.8f} ftz {r_ftz:.8f} added {r_ftz - r_base:+.8f}', flush=True)

# (f) #89 on clean smallest named classes
scores = []
for b, lst in GCM.items():
    if b.startswith('node') or 'kq' in b or 'cache' in b or b in ('result_output',):
        continue
    P = pool(GCM, [b], cap=500_000)
    if P.size > 50000:
        scores.append((float(np.sqrt((P.astype(np.float64) ** 2).mean())), b))
scores.sort()
print('FIX #89 smallest GL classes by RMS:', [(b, round(r, 5)) for r, b in scores[:5]], flush=True)
SP = pool(GCM, [b for _, b in scores[:3]], cap=2_000_000)
xf = SP.astype(np.float64)
E5M2_B7 = BulkFP8('E5M2b7', 5, 2, 7, 'ieee')
_, d0, _ = E5M2.quantize(xf); _, d7, _ = E5M2_B7.quantize(xf)
c0 = int(((xf != 0) & (d0 == 0)).sum()); c7 = int(((xf != 0) & (d7 == 0)).sum())
print(f'FIX #89 pool {[b for _, b in scores[:3]]} n={SP.size:,}: collapse std {c0:,}; bias-7 {c7:,}; change {c7 - c0:+,}', flush=True)
hb('DONE')
