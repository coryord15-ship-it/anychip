#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, CALIB tranche 2 (PC): full-save channel/head/token cells
1056, 1057, 1071, 1072, 1073, 1074, 1087, 1089, 1090 + GPU timing 1080.
fp8bulk embedded verbatim."""
import json, math, os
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
def cast_err(x, scale, fmt=E4M3FN_B):
    xf = np.asarray(x, dtype=np.float64)
    _, deq, kind = fmt.quantize(xf / scale)
    deqc = np.where(kind == 0, deq, np.sign(xf) * fmt.max_finite) * scale
    den = float((xf ** 2).sum())
    return math.sqrt(float(((deqc - xf) ** 2).sum()) / den) if den > 0 else 0.0
def load_full(fn, hid=4096):
    raw = np.fromfile(f'{OUT}/{fn}', dtype=np.float32)
    return raw.reshape(-1, hid).astype(np.float64)
G_ffn = load_full('act_glimmer_base_full_ffn_norm-24.f32')
Q_norm = load_full('actq_l24_full_norm-24.f32')
print('shapes', G_ffn.shape, Q_norm.shape, flush=True)
rng = np.random.default_rng(4141)
def split_rows(X, frac=0.5):
    idx = rng.permutation(X.shape[0])
    return X[idx[:int(X.shape[0] * frac)]], X[idx[int(X.shape[0] * frac):]]
for X, tag in ((G_ffn, 'glimmer_ffn'), (Q_norm, 'qwen4_norm')):
    cal, held = split_rows(X)
    s_chan = np.abs(cal).max(axis=0) / 448.0
    s_tens = np.abs(cal).max() / 448.0
    e_chan = cast_err(held, s_chan); e_tens = cast_err(held, s_tens)
    # 1056: aggregate channel scales -> single scale (median and RMS aggregates)
    s_med = np.median(s_chan); s_rms = np.sqrt((s_chan ** 2).mean())
    out(1056, tensor_set=tag, per_channel=e_chan, per_tensor=e_tens,
        reused_median=cast_err(held, s_med), reused_rms=cast_err(held, s_rms)) if tag == 'glimmer_ffn' else None
    # 1057: split tensor scale by per-channel RMS ratio
    rms = np.sqrt((cal ** 2).mean(axis=0)); rms_ref = np.sqrt((cal ** 2).mean())
    s_split = s_tens * (rms / rms_ref)
    out(1057, tensor_set=tag, split_by_rms=cast_err(held, s_split), per_channel=e_chan, per_tensor=e_tens) if tag == 'glimmer_ffn' else None
# 1071/1072 on Q_norm (rows = token order)
X = Q_norm
cal_all, held = X[:208], X[208:]
e_all = cast_err(held, np.abs(cal_all).max() / 448.0)
cal_early, cal_rand = X[:32], X[rng.choice(208, 32, replace=False)]
out(1071, early32=cast_err(held, np.abs(cal_early).max() / 448.0),
    random32=cast_err(held, np.abs(cal_rand).max() / 448.0), full208=e_all)
cal_nosink = X[1:208]
out(1072, with_first_token=e_all, without_first_token=cast_err(held, np.abs(cal_nosink).max() / 448.0),
    first_token_amax=float(np.abs(X[0]).max()), median_token_amax=float(np.median(np.abs(X).max(axis=1))))
# 1087 per-head: 16 column blocks of 256 on Q_norm
cal, held = split_rows(Q_norm)
s_t = np.abs(cal).max() / 448.0
s_h = np.stack([np.abs(cal[:, i * 256:(i + 1) * 256]).max() / 448.0 for i in range(16)])
err_h = np.mean([cast_err(held[:, i * 256:(i + 1) * 256], s_h[i]) for i in range(16)])
out(1087, per_head=float(err_h), shared=cast_err(held, s_t))
# 1089 scope x domain: calibrate on Glimmer save, test on Qwen4 save (and reverse)
def scope_err(calX, testX, scope):
    if scope == 'tensor': s = np.abs(calX).max() / 448.0
    else: s = np.abs(calX).max(axis=0) / 448.0
    return cast_err(testX, s)
out(1089, tensor_glimmer_to_qwen4=scope_err(G_ffn, Q_norm, 'tensor'),
    channel_glimmer_to_qwen4=scope_err(G_ffn, Q_norm, 'channel'),
    tensor_qwen4_native=scope_err(Q_norm, Q_norm, 'tensor'),
    channel_qwen4_native=scope_err(Q_norm, Q_norm, 'channel'))
# 1090 scope x calibration rows
res = {}
for rows in (8, 32, 128, 416):
    cal = G_ffn[:rows]; held = G_ffn[416:832] if G_ffn.shape[0] >= 832 else G_ffn[rows:]
    if held.shape[0] == 0: held = G_ffn[-100:]
    res[str(rows)] = {'tensor': cast_err(held, np.abs(cal).max() / 448.0),
                      'channel': cast_err(held, np.abs(cal).max(axis=0) / 448.0)}
out(1090, by_calib_rows=res)
# 1073/1074 MoE experts: routing counts from the logits full save + measured size curve
try:
    raw = np.fromfile(f'{OUT}/actq_l24_full_ffn_moe_logits-24.f32', dtype=np.float32)
    print('logits raw size', raw.size, flush=True)
    for nexp in (256, 128, 64):
        if raw.size % nexp == 0:
            LG = raw.reshape(-1, nexp).astype(np.float64); break
    top8 = np.argsort(-LG, axis=1)[:, :8]
    counts = np.bincount(top8.ravel(), minlength=LG.shape[1]).astype(np.float64)
    counts = counts[counts > 0]
    counts.sort()
    total = counts.sum()
    # measured size curve (calib_pc1 #1031): err(n) fit on [50..8000]
    ns = np.array([50, 100, 300, 1000, 3000, 8000.]); es = np.array([0.2592, 0.2134, 0.1440, 0.0481, 0.0308, 0.0265])
    A = np.vstack([np.log(ns), np.ones_like(ns)]).T
    slope, intercept = np.linalg.lstsq(A, np.log(es - 0.024), rcond=None)[0]
    def err_at(n): return float(math.exp(intercept) * max(n, 1) ** slope + 0.024)
    budget = 16384.0 * 40  # nominal calibration tokens x top-1 share basis
    per_exp_n = counts / counts.max() * 8000.0  # busiest expert gets 8000 samples
    errs_nat = [err_at(n) for n in per_exp_n]
    n_bal = np.full_like(per_exp_n, per_exp_n.mean())
    errs_bal = [err_at(n) for n in n_bal]
    out(1073, experts_active=int(len(counts)), busiest_share=float(counts.max() / total),
        rarest_share=float(counts.min() / total), worst_expert_err_natural=float(max(errs_nat)),
        mean_expert_err_natural=float(np.mean(errs_nat)),
        note='routing counts measured from actq_l24 logits save; per-expert error from the measured #1031 size curve (composition, disclosed)')
    out(1074, worst_expert_err_balanced=float(max(errs_bal)), mean_balanced=float(np.mean(errs_bal)),
        worst_natural=float(max(errs_nat)))
except Exception as e:
    out(1073, error=str(e))
# 1080 frozen vs dynamic scale timing (GPU)
import torch
dev = 'cuda'
def bench(fn, reps=50):
    fn(); torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(reps): fn()
    t1.record(); torch.cuda.synchronize()
    return t0.elapsed_time(t1) / reps
res = {}
for (m, k, n) in ((256, 512, 256), (1024, 4096, 1024), (4096, 4096, 4096)):
    A = torch.randn((m, k), device=dev) * 0.7
    B = torch.randn((k, n), device=dev) * 0.5
    sa_fix = torch.tensor(0.01, device=dev); sb_fix = torch.tensor(0.01, device=dev)
    Bm = B.t().contiguous()
    def frozen():
        Aq = (A / sa_fix).to(torch.float8_e4m3fn); Bq = (Bm / sb_fix).to(torch.float8_e4m3fn)
        return torch._scaled_mm(Aq, Bq.t(), scale_a=sa_fix, scale_b=sb_fix, out_dtype=torch.float32)
    def dynamic():
        sa = A.abs().max() / 448.0; sb = B.abs().max() / 448.0
        Aq = (A / sa).to(torch.float8_e4m3fn); Bq = (Bm / sb).to(torch.float8_e4m3fn)
        return torch._scaled_mm(Aq, Bq.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
    res[f'{m}x{k}x{n}'] = {'frozen_ms': bench(frozen), 'dynamic_ms': bench(dynamic)}
out(1080, by_shape=res)
json.dump(RES, open(f'{OUT}/calib_pc2.json', 'w'), default=float)
print('ALL DONE', flush=True)
