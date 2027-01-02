#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""A1 fetch 2: #28 chain numbers per model; #63 Glimmer clamped ranking; #62 E1M6 clamped
values per role; bias scan at 8 decimals with flush shares (#5/#87); raw-name diagnosis
for the missing Qwen4 attn_qkv_mixed class + #59/#62 attn_full if recoverable."""
import json, math, re, struct, time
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
E1M6 = SPLITS['E1M6']; E3M4 = SPLITS['E3M4']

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
print('RAW qkv-ish entry names:', [n for n in QW if 'attn_qkv' in n][:8], flush=True)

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

for tag, P in [('QW', QA), ('GL', GA)]:
    xf = P.astype(np.float64)
    _, d43, _ = E5M2.quantize(E4M3FN.quantize(xf)[1])
    _, d54, _ = E4M3FN.quantize(E5M2.quantize(xf)[1])
    denom = float((xf ** 2).sum())
    r43 = math.sqrt(float(((d43 - xf) ** 2).sum()) / denom)
    r54 = math.sqrt(float(((d54 - xf) ** 2).sum()) / denom)
    print(f'F2 #28 {tag}: e4m3-then-e5m2 {r43:.5f}; e5m2-then-e4m3 {r54:.5f}', flush=True)

for nm, bases in [('K', ['Kcur_rope']), ('V', ['Vcur'])]:
    P = pool(GCM, bases, cap=1_500_000)
    scored = sorted(((grade(f, P)[2], f.name, grade(f, P)[1], grade(f, P)[0]) for f in CANDS))
    print(f'F2 #63 GL {nm}: n={P.size:,}; ' + '; '.join(f'{n_} cl {rc:.5f} (fin {rf:.5f}, ovf {o:.3%})' for rc, n_, o, rf in scored[:3]), flush=True)

TYPES_QW = {'embd': ['model.input_embed', 'ple_embd'], 'norm': ['norm', 'hc_norm'],
    'attn_linear': ['linear_attn_qkvz', 'linear_attn_qkv_mixed', 'q_conv', 'k_conv', 'v_conv', 'conv_output_silu', 'z', 'attn_output', 'linear_attn_out'],
    'ffn': ['ffn_moe_gate', 'ffn_moe_up', 'ffn_moe_swiglu', 'ffn_moe_down', 'ffn_moe_out', 'ffn_gate', 'ffn_up', 'ffn_swiglu', 'ffn_out', 'ffn_shexp_gated'],
    'residual': ['l_last', 'final_output', 'hc_combine', 'hc_inject'], 'state': ['new_state', 'state_predelta']}
TYPES_GL = {'embd': ['embd_norm'], 'norm': ['attn_norm', 'ffn_norm', 'attn_post_norm', 'ffn_post_norm', 'norm'],
    'attn': ['Qcur', 'Qcur_normed', 'Qcur_rope', 'Kcur', 'Kcur_normed', 'Kcur_rope', 'Vcur', 'attn_out', 'attn_gated', 'attn_o_proj'],
    'ffn': ['ffn_inp', 'ffn_gate', 'ffn_up', 'ffn_swiglu', 'ffn_out'], 'residual': ['l_out', 'result_norm']}
for tag, CM, TYPES in [('QW', QCM, TYPES_QW), ('GL', GCM, TYPES_GL)]:
    for tname, bases in TYPES.items():
        P = pool(CM, bases, cap=1_500_000)
        if P.size == 0:
            continue
        rel, ovf, relc, _ = grade(E1M6, P)
        print(f'F2 #62 {tag}/{tname}: E1M6 fin {rel:.5f} cl {relc:.5f} ovf {ovf:.3%}', flush=True)

xf = QA.astype(np.float64)
for b in [10, 12, 14, 15, 16, 18, 20]:
    f = BulkFP8(f'E5M2b{b}', 5, 2, b, 'ieee')
    rel, ovf, relc, _ = grade(f, QA)
    codes, deq, kind = f.quantize(xf)
    flushed = float(((xf != 0) & (deq == 0)).mean())
    print(f'F2 bias {b}: fin {rel:.8f} cl {relc:.8f} ovf {ovf:.6%} flushed {flushed:.4%}', flush=True)

raw_hits = [(n, a.size) for n, a in QW.items() if 'attn_qkv_mixed' in n]
print('F2 attn_qkv_mixed raw entries:', raw_hits[:6], 'total', len(raw_hits), flush=True)
parts = [a for _, a in raw_hits if a.size]
if parts:
    P = np.concatenate(parts)
    if P.size > 2_000_000:
        P = P[np.random.default_rng(7).choice(P.size, 2_000_000, replace=False)]
    print(f'F2 #59 QW/attn_full recovered: n={P.size:,} exact e5m2 {grade(E5M2, P)[3]:.3%} e4m3fn {grade(E4M3FN, P)[3]:.3%}; '
          f'#62 role cl: e4m3fn {grade(E4M3FN, P)[2]:.5f} e3m4 {grade(E3M4, P)[2]:.5f} e5m2 {grade(E5M2, P)[2]:.5f}', flush=True)
hb('DONE')
