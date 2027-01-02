#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, ATTN capture tranche (PC): 1290, 1291, 1292, 1295, 1306,
1325, 1329, 1334, 1354 on act2 cache reservoirs (reshaped to token x channel
matrices - reservoir values are exact samples of the real tensors; positions are
arbitrary, disclosed) + 1375 SDPA probe on GPU. fp8bulk embedded."""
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
            entries[name] = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
    return entries
def base_name(k):
    b = k.split('|')[0]
    return re.sub(r'\s*\((view|permuted|reshaped|transposed)\)\s*$', '', b)
def cast_err(x, scale):
    xf = np.asarray(x, dtype=np.float64)
    _, deq, kind = E4M3FN_B.quantize(xf / scale)
    deqc = np.where(kind == 0, deq, np.sign(xf) * E4M3FN_B.max_finite) * scale
    den = float((xf ** 2).sum())
    return math.sqrt(float(((deqc - xf) ** 2).sum()) / den) if den > 0 else 0.0
def amax_scale(x):
    xf = np.abs(np.asarray(x, dtype=np.float64)); xf = xf[np.isfinite(xf)]
    return xf.max() / 448.0 if xf.size else 1.0
QW = load_bin(f'{OUT}/act2_qwen4.bin')
QC = load_bin(f'{OUT}/act2_qwen4_code.bin')
rng = np.random.default_rng(606)
def get(E, stem, phase):
    v = E.get(f'{stem}|{phase}')
    return v.astype(np.float64) if v is not None and v.size >= 100 else None
# collect cache tensors (layer-parsed)
def cache_layers(E, phase='P'):
    layers = {}
    for k, v in E.items():
        if not k.endswith('|' + phase): continue
        b = base_name(k)
        m = re.match(r'^(cache_[a-z]+)-(\d+)$', b) or re.match(r'^(cache_[a-z]+)_l(\d+)$', b)
        if m and v.size >= 2000:
            layers.setdefault((m.group(1), int(m.group(2))), v.astype(np.float64))
    return layers
CL = cache_layers(QW)
print('cache tensors:', len(CL), flush=True)
# 1295: per-layer KV sensitivity (cast error at own scale)
per = {}
for (kind, L), v in CL.items():
    per.setdefault(L, []).append(cast_err(v[:8192], amax_scale(v)))
if per:
    Ls = sorted(per); vals = [float(np.mean(per[l])) for l in Ls]
    out(1295, layers=Ls, kv_cast_err=vals, trend=float(np.polyfit(Ls, vals, 1)[0]) if len(Ls) > 2 else None)
# reshape a mid-layer K and V into [128, 128]
def mat(E, kind, L, phase='P'):
    v = None
    for (k2, l2), val in cache_layers(E, phase).items():
        if k2 == kind and l2 == L: v = val; break
    if v is None: return None
    side = int(math.isqrt(v.size))
    return v[:side * side].reshape(side, side)
K24 = mat(QW, 'cache_r', 24); V24 = mat(QW, 'cache_s', 24)
if K24 is not None:
    # 1290: per-head (channel blocks of 16) vs per-tensor scale, damage + metadata bytes
    s_t = amax_scale(K24)
    e_t = cast_err(K24, s_t)
    errs_h = []
    for hb in range(8):
        blk = K24[:, hb * 16:(hb + 1) * 16]
        errs_h.append(cast_err(blk, amax_scale(blk)))
    out(1290, per_tensor=e_t, per_head_mean=float(np.mean(errs_h)),
        metadata_bytes_tensor=4, metadata_bytes_per_head=8 * 4)
    # 1291: keys per-channel vs per-token scales
    s_ch = np.abs(K24).max(axis=0) / 448.0
    s_tk = np.abs(K24).max(axis=1, keepdims=True) / 448.0
    out(1291, per_channel=cast_err(K24, s_ch), per_token=cast_err(K24, s_tk), per_tensor=e_t)
if V24 is not None:
    # 1292: values dynamic per-token (own window) vs static (W0-fitted) under drift
    errs_dyn, errs_sta = [], []
    s_static = None
    for w in range(8):
        Vw = mat(QW, 'cache_s', 24, f'W{w}')
        if Vw is None: continue
        if w == 0: s_static = amax_scale(Vw)
        errs_dyn.append(cast_err(Vw, amax_scale(Vw)))
        errs_sta.append(cast_err(Vw, s_static))
    out(1292, dynamic_by_window=[round(float(x), 4) for x in errs_dyn],
        static_by_window=[round(float(x), 4) for x in errs_sta])
# 1306: paged blocks - one scale per 16-token block vs per-tensor, mixed content blocks
if K24 is not None:
    e_t = cast_err(K24, amax_scale(K24))
    errs_b = [cast_err(K24[i * 16:(i + 1) * 16], amax_scale(K24[i * 16:(i + 1) * 16])) for i in range(8)]
    out(1306, per_tensor=e_t, per_block_mean=float(np.mean(errs_b)),
        note='reservoir positions arbitrary; block mixing is statistical, not positional')
# 1325: code vs prose KV damage
def pool_cache(E, phase='P'):
    vs = [v for (k2, l2), v in cache_layers(E, phase).items()]
    return np.concatenate(vs)[:200000] if vs else np.array([])
qp, qc = pool_cache(QW), pool_cache(QC)
if qp.size and qc.size:
    out(1325, prose=cast_err(qp, amax_scale(qp)), code=cast_err(qc, amax_scale(qc)))
# 1329/1334: staleness + per-step damage from windows (cache pools)
sta, own, perwin = [], [], {}
for w in range(8):
    pw = pool_cache(QW, f'W{w}')
    if pw.size < 20000: continue
    perwin[str(w)] = cast_err(pw, amax_scale(pw))
    if w == 0: s0 = amax_scale(pw)
    else:
        sta.append(cast_err(pw, s0)); own.append(perwin[str(w)])
out(1334, damage_by_window=perwin)
if sta: out(1329, stale_scale_err=[round(float(x), 4) for x in sta], own_scale_err=[round(float(x), 4) for x in own])
# 1354: refresh last window in BF16 (exact), older FP8
if perwin:
    errs = []
    for w in range(1, 8):
        pw = pool_cache(QW, f'W{w}')
        if pw.size < 20000: continue
        errs.append(perwin[str(w)])   # older windows FP8 damage (cast err as proxy)
    out(1354, older_fp8_mean=float(np.mean(errs)), refreshed_window_damage=0.0,
        note='damage proxy = per-window cast error; refreshing a window zeroes its cast damage by construction - the question is the older windows share, which stays at the FP8 level')
# 1375: SDPA with FP8 inputs
import torch
import torch.nn.functional as Fn
dev = 'cuda'
res = {}
q = torch.tensor(rng.standard_normal((1, 8, 64, 64)), dtype=torch.float32, device=dev)
k = torch.tensor(rng.standard_normal((1, 8, 64, 64)), dtype=torch.float32, device=dev)
v = torch.tensor(rng.standard_normal((1, 8, 64, 64)), dtype=torch.float32, device=dev)
def q8t(t):
    s = t.abs().max() / 448.0
    return (t / s).to(torch.float8_e4m3fn), s
try:
    q8_, sq = q8t(q); k8_, sk = q8t(k); v8_, sv = q8t(v)
    o = Fn.scaled_dot_product_attention(q8_, k8_, v8_)
    res['fp8_inputs_accepted'] = True
    res['out_dtype'] = str(o.dtype)
except Exception as e:
    res['fp8_inputs_accepted'] = False
    res['error'] = str(e)[:160]
# manual fp8 attention for comparison
q8_, sq = q8t(q); k8_, sk = q8t(k); v8_, sv = q8t(v)
S = (q8_.float() * sq) @ (k8_.float() * sk).transpose(-1, -2) / 8.0
P = torch.softmax(S, dim=-1)
oman = P @ (v8_.float() * sv)
oref = Fn.scaled_dot_product_attention(q, k, v)
res['manual_fp8_err'] = float((oman - oref).norm() / oref.norm())
res['sdpa_bf16_err'] = float((Fn.scaled_dot_product_attention(q.bfloat16(), k.bfloat16(), v.bfloat16()).float() - oref).norm() / oref.norm())
out(1375, **res)
json.dump(RES, open(f'{OUT}/attn_pc1.json', 'w'), default=float)
print('ALL DONE', flush=True)
