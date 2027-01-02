#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 3, A1 analysis: grade the 21 FMT activation ideas plus
the activation legs of #28 and #62 from the captured reservoirs
(act_qwen4 / act_glimmer_base), and #94 via the full-tensor saves + real GGUF weights.
Quantisation via fp8bulk (fp8ref-verified). relRMS convention = campaign grade():
sqrt(sum(err^2 over finite outputs) / sum(x^2 over all))."""
import json, math, re, struct, time
import numpy as np
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')
R = {}
def line(n, s):
    R[str(n)] = s
    print(f'A1 #{n}: {s}', flush=True)

# ---------------- fp8bulk (verbatim from harness/fp8bulk.py) ----------------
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
E4M3STD = BulkFP8('E4M3-STD', 4, 3, 7, 'ieee')
E5M2 = BulkFP8('E5M2', 5, 2, 15, 'ieee')
E5M2_B14 = BulkFP8('E5M2b14', 5, 2, 14, 'ieee')
E5M2_B16 = BulkFP8('E5M2b16', 5, 2, 16, 'ieee')
E5M2_NOINF = BulkFP8('E5M2nf', 5, 2, 15, 'fn')
E5M2_B7 = BulkFP8('E5M2b7', 5, 2, 7, 'ieee')
E4M3_B15 = BulkFP8('E4M3b15', 4, 3, 15, 'fn')
SPLITS = {nm: BulkFP8(nm, e, m, b, 'ieee') for nm, e, m, b in
          [('E1M6', 1, 6, 0), ('E2M5', 2, 5, 1), ('E3M4', 3, 4, 3),
           ('E4M3S', 4, 3, 7), ('E5M2S', 5, 2, 15), ('E6M1', 6, 1, 31)]}
SPLITS['E4M3FN'] = E4M3FN

def grade(fmt, x):
    """Campaign grade(): returns (relRMS_finite, overflow_share, clamped_relRMS, exact_frac)."""
    xf = np.asarray(x, dtype=np.float64)
    codes, deq, kind = fmt.quantize(xf)
    err = deq - xf
    finite = kind == 0
    denom = float((xf ** 2).sum())
    rel = math.sqrt(float((err[finite] ** 2).sum()) / denom) if denom > 0 else 0.0
    deqc = np.where(finite, deq, np.sign(xf) * fmt.max_finite)
    relc = math.sqrt(float(((deqc - xf) ** 2).sum()) / denom) if denom > 0 else 0.0
    return rel, float((~finite).mean()), relc, float((err == 0).mean())

# ---------------- reservoir loading ----------------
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

def class_map(entries):
    cm = {}
    for name, arr in entries.items():
        b, lay = parse_name(name)
        cm.setdefault(b, []).append((name, arr))
    return cm

def pool(cm, bases, cap=4_000_000, seed=7):
    parts = []
    for b in bases:
        for _, arr in cm.get(b, []):
            parts.append(arr)
    if not parts:
        return np.zeros(0, dtype=np.float32)
    x = np.concatenate(parts)
    if x.size > cap:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(x.size, cap, replace=False)]
    return x

hb('loading reservoirs')
QW = load_bin(f'{OUT}/act_qwen4.bin')
GL = load_bin(f'{OUT}/act_glimmer_base.bin')
QCM = class_map(QW); GCM = class_map(GL)
hb(f'qwen4 entries {len(QW)} classes {len(QCM)}; glimmer entries {len(GL)} classes {len(GCM)}')
print('QWEN classes:', sorted(QCM.keys()), flush=True)
print('GLIM classes:', sorted(GCM.keys()), flush=True)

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
QA = pool(QCM, QW_ACT_BASES)
GA = pool(GCM, GL_ACT_BASES)
QP = pool(QCM, ['kq_soft_max'], cap=4_000_000)
GP = pool(GCM, ['kq_soft_max'], cap=4_000_000)
hb(f'pools: QW_ACT {QA.size:,}  GL_ACT {GA.size:,}  QW_PROBS {QP.size:,}  GL_PROBS {GP.size:,}')

# ---------------- per-idea computations ----------------
# #5: e5m2 bias +-1 on Qwen4 activations
parts = []
for nm, f in [('b14', E5M2_B14), ('b15', E5M2), ('b16', E5M2_B16)]:
    rel, ovf, relc, _ = grade(f, QA)
    parts.append(f'{nm}: ovf {ovf:.3%} relRMS {rel:.5f} clamped {relc:.5f}')
line(5, 'Qwen4 ACT pool (n=%d). %s. Lowest combined (clamped-total) at %s' % (
    QA.size, '; '.join(parts), min([('b14', grade(E5M2_B14, QA)[2]), ('b15', grade(E5M2, QA)[2]), ('b16', grade(E5M2_B16, QA)[2])], key=lambda t: t[1])[0]))
hb('#5 done')

# #10: e5m2 without Inf code (freed slot = finite) on activations
p10 = []
for tag, P in [('QW', QA), ('GL', GA)]:
    ci, di, ki = E5M2.quantize(P.astype(np.float64))
    was_inf = ki == 1
    rel_i = grade(E5M2, P)[0]; rel_n = grade(E5M2_NOINF, P)[0]
    s = (f'{tag}: sat-to-Inf under ieee {int(was_inf.sum()):,} of {P.size:,} ({was_inf.mean():.3%}); under the no-Inf '
         f'variant those land finite (table max {E5M2_NOINF.max_finite:.0f}); relRMS {rel_i:.5f} -> {rel_n:.5f}')
    p10.append(s)
    print(f'  #10 {s}', flush=True)
line(10, ' | '.join(p10))
hb('#10 done')

# #15: spacing-doubling (binade boundary) vs activation histogram mass
for tag, P in [('QW', QA), ('GL', GA)]:
    ax = np.abs(P.astype(np.float64)); ax = ax[ax > 0]
    med = np.median(ax)
    kmed = int(round(np.log2(med)))
    best = (0.0, 0)
    for k in range(-20, 12):
        b = 2.0 ** k
        mass = float(((ax >= b / math.sqrt(2)) & (ax < b * math.sqrt(2))).mean())
        if mass > best[0]:
            best = (mass, k)
    bk = 2.0 ** kmed
    mass_med = float(((ax >= bk / math.sqrt(2)) & (ax < bk * math.sqrt(2))).mean())
    print(f'  #15 {tag}: median |x| {med:.4g}; octave around the boundary nearest the median (2^{kmed}) holds '
          f'{mass_med:.1%} of mass; heaviest boundary octave is 2^{best[1]} with {best[0]:.1%}', flush=True)
line(15, 'Doubling points are the binade starts 2^k (both formats share them; step is constant inside a binade). '
         'Mass per boundary octave printed per model above.')
hb('#15 done')

# #19: Qwen4 deciles vs e5m2 binades + code share for middle 90%
ax = np.abs(QA.astype(np.float64))
qs = np.percentile(ax, np.arange(0, 101, 10))
dec = []
for d in range(10):
    lo, hi = qs[d], qs[d + 1]
    blo = int(np.floor(np.log2(max(lo, 1e-30)))); bhi = int(np.floor(np.log2(max(hi, 1e-30))))
    dec.append(f'd{d + 1} [{lo:.3g},{hi:.3g}] binades {blo}..{bhi}')
p5, p95 = np.percentile(ax, [5, 95])
vals = E5M2.vals
inband = int(((vals >= p5) & (vals <= p95)).sum())
print('  #19 deciles: ' + ' | '.join(dec), flush=True)
line(19, f'middle-90% band [{p5:.3g},{p95:.3g}] is served by {inband} of {len(vals)} e5m2 magnitude codes '
         f'({inband / len(vals):.1%}); decile/binade map printed above')
hb('#19 done')

# #28 activation leg: chained quantisation order on activations
for tag, P in [('QW', QA), ('GL', GA)]:
    xf = P.astype(np.float64)
    _, d43, _ = E5M2.quantize(E4M3FN.quantize(xf)[1])
    _, d54, _ = E4M3FN.quantize(E5M2.quantize(xf)[1])
    denom = float((xf ** 2).sum())
    r43 = math.sqrt(float(((d43 - xf) ** 2).sum()) / denom)
    r54 = math.sqrt(float(((d54 - xf) ** 2).sum()) / denom)
    print(f'  #28 act {tag}: e4m3-then-e5m2 relRMS {r43:.5f}; e5m2-then-e4m3 relRMS {r54:.5f}', flush=True)
line(28, 'activation leg printed per model above; weights leg (fp8run-FMT.md): e5m2-then-e4m3 lost less on both checkpoints (0.0569/0.0528 vs 0.0691/0.0691)')
hb('#28 done')

# #30: e4m3 with e5m2 bias (15) vs real activation ranges
for tag, P in [('QW', QA), ('GL', GA)]:
    rel, ovf, relc, _ = grade(E4M3_B15, P)
    rel0, _, _, _ = grade(E4M3FN, P)
    xf = np.abs(P.astype(np.float64))
    flush = float(((xf > 0) & (xf < 2.0 ** -18)).mean())
    print(f'  #30 {tag}: window [{2.0 ** -17:.3g},{E4M3_B15.max_finite:.3g}]; sat share {ovf:.2%} (fn saturates, kind=0; '
          f'share |x|>max {float((xf > E4M3_B15.max_finite).mean()):.2%}); flush-to-zero share {flush:.3%}; '
          f'relRMS {rel:.5f} vs e4m3fn {rel0:.5f}', flush=True)
line(30, 'e4m3-with-bias-15 window sits 8 octaves below e4m3fn; per-model clipping/flush shares printed above')
hb('#30 done')

# #33: code usage on the full Qwen4 activation pool
for fmt in [E4M3FN, E5M2]:
    codes, _, _ = fmt.quantize(QA.astype(np.float64))
    used = int(np.unique(codes).size)
    print(f'  #33 {fmt.name}: {used} of 256 codes produced, {256 - used} unused (pool n={QA.size:,})', flush=True)
line(33, 'code-usage counts printed above (reservoir pool, so unused counts are upper bounds)')
hb('#33 done')

# #43: e5m2 FTZ (subnormals flushed) added error on Qwen4 activations
xf = QA.astype(np.float64)
codes, deq, kind = E5M2.quantize(xf)
deq_ftz = np.where((np.abs(deq) < 2.0 ** -14) & (deq != 0), 0.0, deq)
denom = float((xf ** 2).sum())
fin = kind == 0
r_base = math.sqrt(float(((deq[fin] - xf[fin]) ** 2).sum()) / denom)
r_ftz = math.sqrt(float(((deq_ftz[fin] - xf[fin]) ** 2).sum()) / denom)
nsub = int(((np.abs(deq) < 2.0 ** -14) & (deq != 0)).sum())
line(43, f'Qwen4 ACT: {nsub:,} values ({nsub / xf.size:.2%}) land on e5m2 subnormal codes; FTZ relRMS {r_ftz:.5f} '
         f'vs baseline {r_base:.5f} (added {r_ftz - r_base:+.5f}); added error is {"BELOW" if r_ftz - r_base < r_base else "NOT below"} the baseline')
hb('#43 done')

# #46: dead e5m2 exponent rows on Glimmer activations
codes, _, kind = E5M2.quantize(GA.astype(np.float64))
mag = codes & 0x7F
fields = np.unique(mag[kind == 0] >> 2)
dead = [e for e in range(31) if e not in set(fields.tolist())]
line(46, f'Glimmer ACT (n={GA.size:,}): exponent fields produced {sorted(fields.tolist())}; dead finite rows '
         f'{dead} = {len(dead)} of 31; overflow-to-Inf count {int((kind == 1).sum()):,}')
hb('#46 done')

# #48: sign correlation of e5m2 rounding error on Glimmer activations
xf = GA.astype(np.float64)
codes, deq, kind = E5M2.quantize(xf)
err = deq - xf
m = (kind == 0) & (xf != 0) & (err != 0)
sx = np.sign(xf[m]); se = np.sign(err[m])
corr = float(np.corrcoef(sx, se)[0, 1]) if m.sum() > 10 else float('nan')
mp = float(err[(kind == 0) & (xf > 0)].mean()); mn = float(err[(kind == 0) & (xf < 0)].mean())
line(48, f'Glimmer ACT: corr(sign(x), sign(err)) = {corr:+.4f} over {int(m.sum()):,} signed-error values; '
         f'mean err for x>0 {mp:+.3e}, for x<0 {mn:+.3e}')
hb('#48 done')

# #52: post-softmax band error per format
for tag, P in [('QW', QP), ('GL', GP)]:
    nz = P[P > 0].astype(np.float64)
    if nz.size == 0:
        print(f'  #52 {tag}: NO post-softmax values captured', flush=True); continue
    lo, hi = np.percentile(nz, [10, 90])
    band = nz[(nz >= lo) & (nz <= hi)]
    out = []
    for fmt in [E4M3FN, E5M2]:
        _, dq, _ = fmt.quantize(band)
        ae = math.sqrt(float((((dq - band)) ** 2).mean()))
        re_ = math.sqrt(float((((dq - band)) ** 2).sum()) / float((band ** 2).sum()))
        out.append(f'{fmt.name} absRMS {ae:.3e} relRMS {re_:.4f}')
    print(f'  #52 {tag}: nonzero probs {nz.size:,}; modal band [p10,p90] = [{lo:.3g},{hi:.3g}] ({band.size:,} values): ' + '; '.join(out), flush=True)
line(52, 'post-softmax band verdicts printed per model above')
hb('#52 done')

# #59: exact-representable share in e5m2 by layer type
TYPES_QW = {'embd': ['model.input_embed', 'ple_embd'], 'norm': ['norm', 'hc_norm'],
    'attn_linear': ['linear_attn_qkvz', 'linear_attn_qkv_mixed', 'q_conv', 'k_conv', 'v_conv', 'conv_output_silu', 'z', 'attn_output', 'linear_attn_out'],
    'attn_full': ['attn_qkv_mixed'], 'ffn': ['ffn_moe_gate', 'ffn_moe_up', 'ffn_moe_swiglu', 'ffn_moe_down', 'ffn_moe_out', 'ffn_gate', 'ffn_up', 'ffn_swiglu', 'ffn_out', 'ffn_shexp_gated'],
    'residual': ['l_last', 'final_output', 'hc_combine', 'hc_inject'], 'state': ['new_state', 'state_predelta'], 'result': ['result_norm']}
TYPES_GL = {'embd': ['embd_norm'], 'norm': ['attn_norm', 'ffn_norm', 'attn_post_norm', 'ffn_post_norm', 'norm'],
    'attn': ['Qcur', 'Qcur_normed', 'Qcur_rope', 'Kcur', 'Kcur_normed', 'Kcur_rope', 'Vcur', 'attn_out', 'attn_gated', 'attn_o_proj'],
    'ffn': ['ffn_inp', 'ffn_gate', 'ffn_up', 'ffn_swiglu', 'ffn_out'], 'residual': ['l_out', 'result_norm']}
for tag, CM, TYPES in [('QW', QCM, TYPES_QW), ('GL', GCM, TYPES_GL)]:
    for tname, bases in TYPES.items():
        P = pool(CM, bases, cap=2_000_000)
        if P.size == 0:
            print(f'  #59 {tag}/{tname}: no capture', flush=True); continue
        _, _, _, ex52 = grade(E5M2, P)
        _, _, _, ex43 = grade(E4M3FN, P)
        print(f'  #59 {tag}/{tname}: n={P.size:,} exact-in-e5m2 {ex52:.3%} (e4m3fn {ex43:.3%})', flush=True)
line(59, 'per-layer-type exact-representable shares printed above')
hb('#59 done')

# #61: e5m2 vs bit-traded e4m3 on attention outputs
for tag, CM, bases in [('QW', QCM, ['attn_output', 'linear_attn_out']), ('GL', GCM, ['attn_out', 'attn_o_proj'])]:
    P = pool(CM, bases, cap=2_000_000)
    if P.size == 0:
        print(f'  #61 {tag}: no capture', flush=True); continue
    r52, o52, _, _ = grade(E5M2, P); r43, o43, _, _ = grade(E4M3STD, P)
    print(f'  #61 {tag}: attn-out n={P.size:,}: e5m2 relRMS {r52:.5f} (ovf {o52:.3%}); e4m3(bit-traded) relRMS {r43:.5f} (ovf {o43:.3%}) '
          f'-> {"precision" if r43 < r52 else "range"} dominates', flush=True)
line(61, 'attention-output bit-trade verdicts printed per model above')
hb('#61 done')

# #62 activation roles: best split per role (layer type)
CANDS = list(SPLITS.values())
for tag, CM, TYPES in [('QW', QCM, TYPES_QW), ('GL', GCM, TYPES_GL)]:
    for tname, bases in TYPES.items():
        P = pool(CM, bases, cap=1_500_000)
        if P.size == 0:
            continue
        scored = sorted(((grade(f, P)[0], f.name) for f in CANDS))
        print(f'  #62 act {tag}/{tname}: best {scored[0][1]} {scored[0][0]:.5f}; worst {scored[-1][1]} {scored[-1][0]:.5f}; '
              f'e4m3fn {grade(E4M3FN, P)[0]:.5f} e5m2 {grade(E5M2, P)[0]:.5f}', flush=True)
line(62, 'activation-role best splits printed above; weights-role leg in fp8run-FMT.md')
hb('#62 done')

# #63: K vs V best split
for tag, CM, kb, vb in [('GL', GCM, ['Kcur_rope'], ['Vcur']), ('QW', QCM, ['cache_k'], ['cache_v'])]:
    PK = pool(CM, kb, cap=1_500_000); PV = pool(CM, vb, cap=1_500_000)
    if PK.size == 0 or PV.size == 0:
        print(f'  #63 {tag}: K pool {PK.size:,}, V pool {PV.size:,} - skipped', flush=True); continue
    sk = sorted(((grade(f, PK)[0], f.name) for f in CANDS)); sv = sorted(((grade(f, PV)[0], f.name) for f in CANDS))
    print(f'  #63 {tag}: K best {sk[0][1]} {sk[0][0]:.5f} (e4m3fn {grade(E4M3FN, PK)[0]:.5f}, e5m2 {grade(E5M2, PK)[0]:.5f}); '
          f'V best {sv[0][1]} {sv[0][0]:.5f} (e4m3fn {grade(E4M3FN, PV)[0]:.5f}, e5m2 {grade(E5M2, PV)[0]:.5f})', flush=True)
line(63, 'K/V best-split verdicts printed above (Glimmer Kcur_rope/Vcur; Qwen4 cache tensors if captured)')
hb('#63 done')

# #66: residual-stream code density vs local error (Qwen4)
RES = pool(QCM, ['l_last'], cap=4_000_000)
if RES.size == 0:
    RES = pool(QCM, ['final_output', 'ffn_out'], cap=4_000_000)
ax = np.abs(RES.astype(np.float64))
for fmt in [E4M3FN, E5M2]:
    codes, deq, kind = fmt.quantize(RES.astype(np.float64))
    err2 = (deq - RES.astype(np.float64)) ** 2
    bins = []
    for k in range(-14, 8):
        m = (ax >= 2.0 ** k) & (ax < 2.0 ** (k + 1)) & (kind == 0)
        if m.sum() < 1000:
            continue
        loc = math.sqrt(float(err2[m].sum()) / float((ax[m] ** 2).sum()))
        dens = int(((fmt.vals >= 2.0 ** k) & (fmt.vals < 2.0 ** (k + 1))).sum())
        bins.append((k, loc, dens))
    if len(bins) >= 4:
        dens_a = np.array([b[2] for b in bins], dtype=float); err_a = np.array([b[1] for b in bins])
        cc = float(np.corrcoef(np.log(np.maximum(dens_a, 0.5)), np.log(err_a))[0, 1])
        print(f'  #66 {fmt.name}: {len(bins)} octave bins; corr(log code-density, log local relRMS) = {cc:+.3f}; '
              f'densest bin 2^{max(bins, key=lambda b: b[2])[0]} ({max(b[2] for b in bins)} codes), sparsest 2^{min(bins, key=lambda b: b[2])[0]} ({min(b[2] for b in bins)})', flush=True)
line(66, 'residual-stream (l_last) density/error correlations printed above')
hb('#66 done')

# #68: e5m2 floor waste on Qwen4 activations
ax = np.abs(QA.astype(np.float64)); nzmin = float(ax[ax > 0].min())
below = int((E5M2.vals < nzmin).sum()) - 1  # exclude the zero code itself
line(68, f'smallest nonzero |activation| in Qwen4 pool {nzmin:.3g}; e5m2 magnitude codes below it: {below} of '
         f'{len(E5M2.vals)} ({below / len(E5M2.vals):.1%} of the magnitude table; {2 * below} of 256 signed codes)')
hb('#68 done')

# #87: ideal e5m2 bias for the Qwen4 distribution
scan = []
for b in range(10, 21):
    f = BulkFP8(f'E5M2b{b}', 5, 2, b, 'ieee')
    scan.append((grade(f, QA)[2], b))
scan.sort()
line(87, 'bias scan by clamped-total relRMS: ' + ', '.join(f'b{b} {r:.5f}' for r, b in scan) +
     f'. Ideal bias {scan[0][1]}, offset {scan[0][1] - 15:+d} from standard 15')
hb('#87 done')

# #89: e5m2 with e4m3 bias (7) - zero-collapse on the smallest tensors
def load_stats(path):
    txt = open(path).read()
    txt = re.sub(r':\s*-inf\b', ': -1e30', txt); txt = re.sub(r':\s*inf\b', ': 1e30', txt)
    txt = re.sub(r':\s*nan\b', ': 0', txt)
    return json.loads(txt)
gst = load_stats(f'{OUT}/act_glimmer_base.stats.json')
cands = [(s['rms'], n) for n, s in gst.items() if s['finite'] > 100000 and 'kq' not in n and 'prob' not in n and 'logit' not in n]
cands.sort()
small_names = [n for _, n in cands[:8]]
parts = [GL[n] for n in small_names if n in GL]
SP = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
if SP.size:
    xf = SP.astype(np.float64)
    _, d0, _ = E5M2.quantize(xf); _, d7, _ = E5M2_B7.quantize(xf)
    c0 = int(((xf != 0) & (d0 == 0)).sum()); c7 = int(((xf != 0) & (d7 == 0)).sum())
    line(89, f'smallest Glimmer tensors ({", ".join(small_names[:4])}...; n={SP.size:,}): zero-collapse under standard '
             f'e5m2 {c0:,}; under e5m2-with-bias-7 {c7:,}; change {c7 - c0:+,}')
else:
    line(89, 'no small-tensor pool available')
hb('#89 done')

# #97: e5m2 win probability vs e4m3fn on Glimmer activations, by magnitude band
xf = GA.astype(np.float64)
_, d52, k52 = E5M2.quantize(xf); _, d43, k43 = E4M3FN.quantize(xf)
ax = np.abs(xf)
e52 = np.abs(d52 - xf) / np.maximum(ax, 1e-30); e43 = np.abs(d43 - xf) / np.maximum(ax, 1e-30)
valid = (ax > 0) & (k52 == 0)
bands = [(-1e30, 2.0 ** -10, '<2^-10'), (2.0 ** -10, 2.0 ** -6, '2^-10..2^-6'), (2.0 ** -6, 2.0 ** -2, '2^-6..2^-2'),
         (2.0 ** -2, 1.0, '2^-2..1'), (1.0, 8.0, '1..8'), (8.0, 1e30, '>8')]
bp = []
for lo, hi, nm in bands:
    m = valid & (ax >= lo) & (ax < hi)
    if m.sum() > 100:
        bp.append(f'{nm}: P(e5m2 wins) {float((e52[m] < e43[m]).mean()):.3f} (n={int(m.sum()):,})')
line(97, f'overall P(e5m2 lower rel err than e4m3fn) {float((e52[valid] < e43[valid]).mean()):.3f}; ' + '; '.join(bp))
hb('#97 done')

# #108: share of values near a rounding boundary
def boundary_share(fmt, x):
    ax = np.abs(np.asarray(x, dtype=np.float64))
    ax = ax[(ax > 0) & (ax <= fmt.max_finite)]
    v = fmt.vals
    idx = np.searchsorted(v, ax, side='left')
    idx = np.clip(idx, 1, len(v) - 1)
    lo = v[idx - 1]; hi = v[idx]
    mid = (lo + hi) / 2; step = hi - lo
    ratio = np.abs(ax - mid) / np.maximum(step, 1e-300)
    return float((ratio < 0.05).mean()), float(ratio.mean()), ax.size
for fmt in [E4M3FN, E5M2]:
    s05, mr, n = boundary_share(fmt, QA)
    print(f'  #108 {fmt.name}: share within 5% of step of a midpoint {s05:.3f}; mean |dist|/step {mr:.3f} (n={n:,})', flush=True)
line(108, 'rounding-boundary proximity on the Qwen4 ACT pool printed above (uniform-random expectation for the 5% band is 0.10)')
hb('#108 done')

# #110: exponential tail matched to measured tails; ranking flip scan
def tail_params(P):
    ax = np.abs(P.astype(np.float64)); ax = ax[ax > 0]
    p50 = float(np.median(ax)); p90 = float(np.percentile(ax, 90))
    excess = ax[ax > p90] - p90
    lam = 1.0 / float(excess.mean()) if excess.size else 1.0
    return p50, p90, lam
p50, p90, lam = tail_params(np.concatenate([QA, GA]))
sigma = p50 / 0.6745
rng = np.random.default_rng(42)
pure = rng.exponential(1.0 / lam, 1_000_000) * rng.choice([-1.0, 1.0], 1_000_000)
r43p, _, _, _ = grade(E4M3FN, pure); r52p, _, _, _ = grade(E5M2, pure)
flips = []
for w in [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]:
    core = np.abs(rng.normal(0, sigma, 1_000_000))
    tail = p90 + rng.exponential(1.0 / lam, 1_000_000)
    mix = np.where(rng.random(1_000_000) < w, tail, core) * rng.choice([-1.0, 1.0], 1_000_000)
    a, _, _, _ = grade(E4M3FN, mix); b, _, _, _ = grade(E5M2, mix)
    flips.append(f'w={w}: e4m3fn {a:.5f} vs e5m2 {b:.5f} ({"e5m2" if b < a else "e4m3fn"})')
line(110, f'measured tails: p50 {p50:.3g}, p90 {p90:.3g}, exponential tail rate {lam:.3g}. Pure exponential: '
          f'e4m3fn {r43p:.5f} vs e5m2 {r52p:.5f}. Mixture scan: ' + '; '.join(flips))
hb('#110 done')

with open(f'{OUT}/a1_results.json', 'w') as f:
    json.dump(R, f, indent=1)
hb('A1 analysis (except #94) written to a1_results.json')

# ---------------- #94: single-code corruption through a real layer ----------------
def read_gguf_tensor(path, want):
    with open(path, 'rb') as f:
        magic, version, nt, nkv = struct.unpack('<I I Q Q', f.read(24))
        assert magic == 0x46554747, hex(magic)
        def rd_str(f):
            ln = struct.unpack('<Q', f.read(8))[0]
            return f.read(ln).decode('utf-8', 'replace')
        def rd_val(f, t):
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if t == 8: return rd_str(f)
            if t == 9:
                et, ln = struct.unpack('<I Q', f.read(12))
                return [rd_val(f, et) for _ in range(ln)]
            return f.read(sizes[t])
        align = 32
        for _ in range(nkv):
            k = rd_str(f); t = struct.unpack('<I', f.read(4))[0]
            v = rd_val(f, t)
            if k == 'general.alignment':
                align = v if isinstance(v, int) else int.from_bytes(v, 'little')
        found = None; names24 = []
        for _ in range(nt):
            name = rd_str(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
            tt = struct.unpack('<I', f.read(4))[0]
            off = struct.unpack('<Q', f.read(8))[0]
            if name == want:
                found = (dims, tt, off)
            if 'blk.24.' in name:
                names24.append(name)
        data_start = (f.tell() + align - 1) // align * align
    return data_start, found, names24

def scale_min_k4_vec(j, scales):
    if j < 4:
        return (scales[:, j] & 63).astype(np.float32), (scales[:, j + 4] & 63).astype(np.float32)
    sc = (scales[:, j + 4] & 0xF) | ((scales[:, j - 4] >> 6) << 4)
    mn = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)

def dequant_q4k(raw, n_blocks):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 144)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32).ravel()
    dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32).ravel()
    scales = b[:, 4:16]
    qs = b[:, 16:144]
    out = np.empty((n_blocks, 256), dtype=np.float32)
    for sub in range(8):
        sc, mn = scale_min_k4_vec(sub, scales)
        qb = qs[:, (sub // 2) * 32:(sub // 2) * 32 + 32]
        nib = (qb & 0xF) if sub % 2 == 0 else (qb >> 4)
        out[:, sub * 32:(sub + 1) * 32] = d[:, None] * sc[:, None] * nib.astype(np.float32) - dmin[:, None] * mn[:, None]
    return out.ravel()

def code_lut(fmt):
    """value for every byte code (nan where the code is a NaN code)."""
    lut = np.full(256, np.nan)
    for v, c in zip(fmt.vals, fmt.codes):
        lut[int(c)] = v; lut[int(c) | 0x80] = -v
    if fmt.specials == 'ieee':
        lut[fmt.inf_code] = np.inf; lut[fmt.inf_code | 0x80] = -np.inf
    return lut

def neighbour_lut(fmt):
    lut = code_lut(fmt)
    finite_mags = sorted(int(c) for c in fmt.codes)
    top = finite_mags[-1]
    nb = np.zeros(256)
    for b in range(256):
        s = b & 0x80; m = b & 0x7F
        if m == top or (m + 1) not in finite_mags:
            m2 = m - 1 if m > 0 else m + 1
        else:
            m2 = m + 1
        nb[b] = lut[s | m2]
    return nb

try:
    import torch
    os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
    GGUF94 = '/mnt/nvme-stage/our-exl3/doors/glimmer/glimmer-baseline-q4km.gguf'
    sites = [('ffn_norm-24', f'{OUT}/act_glimmer_base_full_ffn_norm-24.f32', 'blk.24.ffn_gate.weight'),
             ('attn_norm-24', f'{OUT}/act_glimmer_base_full_attn_norm-24.f32', 'blk.24.attn_q.weight')]
    results94 = []
    for xname, xpath, wname in sites:
        ds, found, names24 = read_gguf_tensor(GGUF94, wname)
        assert found is not None, f'{wname} not found; blk.24 tensors: {names24}'
        dims, tt, off = found
        assert tt == 12, f'{wname} type {tt} != Q4_K'
        n_in, n_out = int(dims[0]), int(dims[1])
        nblocks = (n_in * n_out) // 256
        with open(GGUF94, 'rb') as f:
            f.seek(ds + off); raw = f.read(nblocks * 144)
        W = dequant_q4k(raw, nblocks).reshape(n_out, n_in)
        X = np.fromfile(xpath, dtype=np.float32).reshape(-1, n_in)
        hb(f'#94 site {xname}: X {X.shape} W {W.shape}')
        Wt = torch.tensor(W, device='cuda')
        Xt = torch.tensor(X, device='cuda')
        ref = Xt @ Wt.T
        refn = float(torch.linalg.norm(ref))
        for fmt in [E4M3FN, E5M2]:
            codes, deq, kind = fmt.quantize(X.astype(np.float64))
            base = torch.tensor(deq.astype(np.float32), device='cuda') @ Wt.T
            base_d = float(torch.linalg.norm(base - ref)) / refn
            nbl = neighbour_lut(fmt)
            deq_n = nbl[codes]
            worst = (0.0, -1, 0)
            for c in np.unique(codes):
                m = codes == c
                X2 = np.where(m, deq_n, deq).astype(np.float32)
                out2 = torch.tensor(X2, device='cuda') @ Wt.T
                d = float(torch.linalg.norm(out2 - ref)) / refn
                if d > worst[0]:
                    worst = (d, int(c), int(m.sum()))
            results94.append(f'{xname}/{fmt.name}: worst code 0x{worst[1]:02X} (x{worst[2]:,}) delta {worst[0]:.4f}; '
                             f'plain-quant delta {base_d:.4f}')
            print(f'  #94 {results94[-1]}', flush=True)
        del Wt, Xt, ref
        torch.cuda.empty_cache()
    line(94, ' | '.join(results94))
except Exception as e:
    import traceback; traceback.print_exc()
    line(94, f'FAILED: {e}')
hb('#94 done')
with open(f'{OUT}/a1_results.json', 'w') as f:
    json.dump(R, f, indent=1)
hb('DONE - a1_results.json final')
