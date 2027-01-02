#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 5, accum_lab3: ACCUM rounding & compensation legs
(#256, #257, #258, #259, #261, #262, #273, #274, #275, #278, #279, #280, #281,
#308, #309, #310, #326, #327, #336). Same product engine as labs 1-2 plus
stochastic rounding, truncation, Kahan/Neumaier compensation, and small
training-loop probes. Per-leg checkpointing."""
import json, time
import numpy as np

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/accum_lab3.json'
R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try:
        with open(OUT, 'w') as f: json.dump(R, f, indent=1, default=float)
    except Exception as e:
        print('checkpoint failed:', e, flush=True)

def build_table(nbits, ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(1 << (nbits - 1)):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee': continue
            if m == (1 << mbits) - 1: continue
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        elif e == 0: v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else: v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v); codes.append(c)
    return np.array(vals), np.array(codes, dtype=np.int64)

class Fmt:
    def __init__(self, name, nbits, ebits, mbits, bias, specials):
        self.name, self.mbits, self.specials = name, mbits, specials
        self.vals, self.codes = build_table(nbits, ebits, mbits, bias, specials)
        self.max_finite = float(self.vals[-1])
        self.top_mid = float(self.vals[-1] + (self.vals[-1] - self.vals[-2]) / 2)
    def q(self, x):
        x = np.asarray(x, dtype=np.float64)
        ax = np.abs(x); v, c = self.vals, self.codes
        idx = np.searchsorted(v, ax)
        idxc = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idxc] == ax)
        hi_i = idxc; lo_i = np.maximum(idx - 1, 0)
        d_lo = ax - v[lo_i]; d_hi = v[hi_i] - ax
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & (((c[lo_i] & ((1 << self.mbits) - 1)) % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        pick = np.where(exact, idxc, pick)
        deq = v[pick].copy()
        over = ax > self.max_finite
        if over.any():
            if self.specials == 'ieee':
                deq = np.where(over & (ax > self.top_mid), np.inf, deq)
            else:
                deq = np.where(over, self.max_finite, deq)
        deq = np.where(x < 0, -deq, deq)
        deq = np.where(x == 0, 0.0, deq)
        return deq
    def q_trunc(self, x):
        x = np.asarray(x, dtype=np.float64)
        ax = np.abs(x); v = self.vals
        idx = np.searchsorted(v, ax)
        lo_i = np.maximum(idx - 1, 0)
        deq = v[lo_i].copy()
        deq = np.where(ax > self.max_finite, self.max_finite, deq)
        deq = np.where(x < 0, -deq, deq)
        deq = np.where(x == 0, 0.0, deq)
        return deq
    def q_sr(self, x, rng):
        x = np.asarray(x, dtype=np.float64)
        ax = np.abs(x); v = self.vals
        idx = np.searchsorted(v, ax)
        idxc = np.minimum(idx, len(v) - 1)
        lo_i = np.maximum(idx - 1, 0)
        d_lo = ax - v[lo_i]; d_hi = v[idxc] - ax
        span = d_lo + d_hi
        p_hi = np.where(span > 0, d_lo / np.where(span > 0, span, 1.0), 0.0)
        pick = np.where(rng.random(ax.shape) < p_hi, idxc, lo_i)
        deq = v[pick].copy()
        deq = np.where(ax > self.max_finite, self.max_finite, deq)
        deq = np.where(x < 0, -deq, deq)
        deq = np.where(x == 0, 0.0, deq)
        return deq

E4M3 = Fmt('e4m3fn', 8, 4, 3, 7, 'fn')
MF = E4M3.max_finite

def to_bf16(x):
    x = np.asarray(x, dtype=np.float64).astype(np.float32)
    u = x.view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000)
    return r.view(np.float32).astype(np.float64)

def to_bf16_trunc(x):
    x = np.asarray(x, dtype=np.float64).astype(np.float32)
    u = x.view(np.uint32) & 0xFFFF0000
    return u.view(np.float32).astype(np.float64)

def to_bf16_sr(x, rng):
    x = np.asarray(x, dtype=np.float64).astype(np.float32)
    u = x.view(np.uint32)
    add = (rng.random(x.shape) * 65536).astype(np.uint32)
    r = ((u + add) & 0xFFFF0000)
    return r.view(np.float32).astype(np.float64)

def rnd(x, prec):
    if prec == 'f64': return x
    if prec == 'f32': return np.asarray(x, dtype=np.float64).astype(np.float32).astype(np.float64)
    if prec == 'bf16': return to_bf16(x)
    if prec == 'e4m3': return E4M3.q(x)
    raise ValueError(prec)

def accum_serial(P, prec):
    acc = np.zeros(P.shape[0], dtype=np.float64)
    for k in range(P.shape[1]):
        acc = rnd(acc + P[:, k], prec)
    return acc

def accum_sr_bf16(P, rng):
    acc = np.zeros(P.shape[0], dtype=np.float64)
    for k in range(P.shape[1]):
        acc = to_bf16_sr(acc + P[:, k], rng)
    return acc

def relerr(a, ref):
    return float(np.sqrt(np.mean((a - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))

def make_products(rng, trials, K, sigma=1.0):
    a = rng.standard_normal((trials, K)) * sigma
    b = rng.standard_normal((trials, K)) * sigma
    sa = np.abs(a).max(axis=1, keepdims=True) / MF
    sb = np.abs(b).max(axis=1, keepdims=True) / MF
    aq = np.clip(E4M3.q(a / sa) * sa, -MF * sa, MF * sa)
    bq = np.clip(E4M3.q(b / sb) * sb, -MF * sb, MF * sb)
    return aq * bq

rng = np.random.default_rng(256)

# ---------- #256/#258: SR in the accumulator ----------
P = make_products(rng, 64, 16384)
ref = P.sum(axis=1)
rne = accum_serial(P, 'bf16')
sr_outs = np.stack([accum_sr_bf16(P, np.random.default_rng(1000 + i)) for i in range(16)])
sr_mean = sr_outs.mean(axis=0)
R['256'] = {'rne_bias_mean_signed_relerr': float(np.mean((rne - ref) / (np.abs(ref) + 1e-30))),
            'sr_bias_mean_signed_relerr': float(np.mean((sr_mean - ref) / (np.abs(ref) + 1e-30))),
            'rne_relrms': relerr(rne, ref),
            'sr_relrms_of_mean': relerr(sr_mean, ref),
            'sr_single_run_relrms_mean': float(np.mean([relerr(sr_outs[i], ref) for i in range(16)]))}
R['258'] = {'run_to_run_std_of_outputs': float(sr_outs.std(axis=0).mean()),
            'spread_as_fraction_of_dot_magnitude': float(sr_outs.std(axis=0).mean() / (np.abs(ref).mean() + 1e-30)),
            'max_run_to_run_range': float((sr_outs.max(axis=0) - sr_outs.min(axis=0)).max())}
prog('#256/#258 done')

# ---------- #257: SR at storage only ----------
a = rng.standard_normal((64, 4096)); b = rng.standard_normal((64, 4096))
sa = np.abs(a).max(axis=1, keepdims=True) / MF; sb = np.abs(b).max(axis=1, keepdims=True) / MF
def q_store(x, s, mode, r=None):
    if mode == 'rne': return np.clip(E4M3.q(x / s) * s, -MF * s, MF * s)
    if mode == 'sr': return np.clip(E4M3.q_sr(x / s, r) * s, -MF * s, MF * s)
refv = (a * b).sum(axis=1)
base = relerr(accum_serial(q_store(a, sa, 'rne') * q_store(b, sb, 'rne'), 'f32'), refv)
sr_store = relerr(accum_serial(q_store(a, sa, 'sr', rng) * q_store(b, sb, 'sr', rng), 'f32'), refv)
# SR everywhere arm: SR storage + SR bf16 accumulation, error vs same ref
P_sr = q_store(a, sa, 'sr', rng) * q_store(b, sb, 'sr', rng)
sr_every = relerr(accum_sr_bf16(P_sr, rng), refv)
base_bf16 = relerr(accum_serial(q_store(a, sa, 'rne') * q_store(b, sb, 'rne'), 'bf16'), refv)
R['257'] = {'baseline_rne_storage_fp32acc_err': base, 'sr_storage_fp32acc_err': sr_store,
            'baseline_rne_storage_bf16acc_err': base_bf16, 'sr_everywhere_err': sr_every,
            'note': 'storage-SR benefit measured on the fp32-acc arm; SR-everywhere arm changes the accumulator too'}
prog('#257 done')

# ---------- #259: truncation bias at conversion ----------
aq_t = np.clip(E4M3.q_trunc(a / sa) * sa, -MF * sa, MF * sa)
bq_t = np.clip(E4M3.q_trunc(b / sb) * sb, -MF * sb, MF * sb)
aq_r = np.clip(E4M3.q(a / sa) * sa, -MF * sa, MF * sa)
bq_r = np.clip(E4M3.q(b / sb) * sb, -MF * sb, MF * sb)
out_t = (aq_t * bq_t).sum(axis=1); out_r = (aq_r * bq_r).sum(axis=1)
R['259'] = {'trunc_mean_signed_bias': float(np.mean((out_t - refv) / (np.abs(refv) + 1e-30))),
            'rne_mean_signed_bias': float(np.mean((out_r - refv) / (np.abs(refv) + 1e-30))),
            'trunc_mean_magnitude_ratio': float(np.mean(np.abs(out_t) / (np.abs(refv) + 1e-30)))}
prog('#259 done')

# ---------- #261: rounding mode at weight vs activation conversion ----------
def dot_err(aq, bq):
    return relerr((aq * bq).sum(axis=1), refv)
R['261'] = {'both_rne': dot_err(aq_r, bq_r), 'weights_trunc_act_rne': dot_err(aq_t, bq_r),
            'weights_rne_act_trunc': dot_err(aq_r, bq_t), 'both_trunc': dot_err(aq_t, bq_t),
            'note': 'first-named operand treated as weights, second as activations; symmetric construction - ranking reflects operand role in this probe only via position'}
prog('#261 done')

# ---------- #262: output conversion share ----------
Pq = aq_r * bq_r
no_out = accum_serial(Pq, 'f32')
with_out = E4M3.q(no_out / (np.abs(no_out).max() / MF)) * (np.abs(no_out).max() / MF)
e_no = relerr(no_out, refv); e_with = relerr(with_out, refv)
R['262'] = {'err_without_output_conversion': e_no, 'err_with_output_conversion': e_with,
            'fraction_of_total_error_variance_from_output_conversion': float(max(0.0, (e_with ** 2 - e_no ** 2)) / (e_with ** 2 + 1e-30))}
prog('#262 done')

# ---------- #326/#327: product rounding ----------
Praw = a * b
R['326'] = {'products_rounded_bf16_fp32_acc_err': relerr(accum_serial(to_bf16(Praw), 'f32'), refv),
            'products_exact_bf16_acc_err': relerr(accum_serial(Praw, 'bf16'), refv),
            'products_exact_fp32_acc_err': relerr(accum_serial(Praw, 'f32'), refv)}
R['327'] = {'products_bf16_in_f32_acc_err': relerr(accum_serial(to_bf16(Praw), 'f32'), refv),
            'products_e4m3_in_f32_acc_err': relerr(accum_serial(Pq, 'f32'), refv),
            'products_exact_in_f32_acc_err': relerr(accum_serial(Praw, 'f32'), refv)}
prog('#326/#327 done')

# ---------- #278/#279/#280: compensation ----------
def accum_kahan(P, prec='bf16'):
    acc = np.zeros(P.shape[0]); c = np.zeros(P.shape[0])
    for k in range(P.shape[1]):
        y = rnd(P[:, k] - c, prec)
        t = rnd(acc + y, prec)
        c = rnd(rnd(t - acc, prec) - y, prec)
        acc = t
    return acc
def accum_neumaier(P, prec='bf16'):
    acc = np.zeros(P.shape[0]); c = np.zeros(P.shape[0])
    for k in range(P.shape[1]):
        t = rnd(acc + P[:, k], prec)
        big = np.abs(acc) >= np.abs(P[:, k])
        c = c + np.where(big, rnd(rnd(acc - t, prec) + P[:, k], prec), rnd(rnd(P[:, k] - t, prec) + acc, prec))
        acc = t
    return rnd(acc + c, prec)
Pk = make_products(rng, 64, 4096); refk = Pk.sum(axis=1)
t1 = time.time(); e_plain = relerr(accum_serial(Pk, 'bf16'), refk); t_plain = time.time() - t1
t1 = time.time(); e_kahan = relerr(accum_kahan(Pk), refk); t_kahan = time.time() - t1
e_neu = relerr(accum_neumaier(Pk), refk)
R['278'] = {'plain_bf16_err': e_plain, 'kahan_bf16_err': e_kahan,
            'error_reduction_factor': e_plain / e_kahan if e_kahan > 0 else None,
            'time_ratio_kahan_over_plain_emulation': t_kahan / t_plain}
R['279'] = {'neumaier_err': e_neu,
            'share_of_kahan_reduction_retained': float((e_plain - e_neu) / (e_plain - e_kahan)) if e_plain > e_kahan else None}
bins = {}
for label, lo, hi in [('low_cancellation', 0.3, 1.01), ('medium', 0.03, 0.3), ('high_cancellation', 0.0, 0.03)]:
    errs_p, errs_k = [], []
    for trial in range(24):
        v = make_products(rng, 1, 4096)
        v = v - v.mean(axis=1, keepdims=True) * (1 - (lo + hi) / 2)
        rr = v.sum(axis=1)
        cr = float(np.abs(rr[0]) / (np.abs(v).sum() + 1e-30))
        if lo <= cr < hi or (label == 'low_cancellation' and cr >= lo):
            errs_p.append(relerr(accum_serial(v, 'bf16'), rr))
            errs_k.append(relerr(accum_kahan(v), rr))
    bins[label] = {'n': len(errs_p), 'plain_err_mean': float(np.mean(errs_p)) if errs_p else None,
                   'kahan_err_mean': float(np.mean(errs_k)) if errs_k else None}
R['280'] = bins
prog('#278/#279/#280 done')

# ---------- #281: tiny products / subnormal bias ----------
tiny = rng.standard_normal((64, 4096)) * 0.004  # products of two such ~ 1.6e-5, partials in e4m3 subnormal/low range
tp = tiny * (rng.standard_normal((64, 4096)) * 0.004)
acc = np.zeros(64)
for k in range(4096):
    acc = E4M3.q(acc + tp[:, k])
reft = tp.sum(axis=1)
R['281'] = {'e4m3_acc_mean_signed_bias_on_tiny_products': float(np.mean((acc - reft) / (np.abs(reft) + 1e-30))),
            'e4m3_acc_relrms_tiny': relerr(acc, reft),
            'fp32_acc_relrms_tiny': relerr(accum_serial(tp, 'f32'), reft),
            'share_of_partials_in_subnormal_range': float(np.mean(np.abs(np.cumsum(tp, axis=1)) < 2 ** -6))}
prog('#281 done')

# ---------- #273: microbatch gradient accumulation drift ----------
G = rng.standard_normal((512, 256)) * 0.02  # 512 microbatch gradients
refg = G.sum(axis=0)
gq = np.clip(E4M3.q(G / (np.abs(G).max() / MF)) * (np.abs(G).max() / MF), -MF * (np.abs(G).max() / MF), MF * (np.abs(G).max() / MF))
arm_fp8acc = accum_serial(gq.T, 'e4m3')
arm_fp32acc = accum_serial(gq.T, 'f32')
R['273'] = {'fp8_accumulated_drift_relrms': relerr(arm_fp8acc, refg),
            'fp32_accumulated_relrms': relerr(arm_fp32acc, refg),
            'fp8_acc_mean_signed_bias': float(np.mean((arm_fp8acc - refg) / (np.abs(refg) + 1e-30)))}
prog('#273 done')

# ---------- #274/#275: training probe ----------
def train_probe(acc_mode, order_seed=None, steps=200):
    r = np.random.default_rng(42)
    X = r.standard_normal((128, 16)); w_true = r.standard_normal(16)
    y = X @ w_true + r.standard_normal(128) * 0.1
    w = np.zeros(16)
    idx = np.arange(128)
    if order_seed is not None:
        idx = np.random.default_rng(order_seed).permutation(128)
    lr = 0.05
    for s in range(steps):
        mb = idx[(s * 8) % 128:(s * 8) % 128 + 8] if (s * 8) % 128 + 8 <= 128 else idx[(s * 8) % 128:]
        if len(mb) == 0: mb = idx[:8]
        grad = X[mb].T @ (X[mb] @ w - y[mb]) / len(mb)
        upd = -lr * grad
        if acc_mode == 'fp32':
            w = w + upd
        elif acc_mode == 'store_fp8_acc_fp32':
            s_ = np.abs(upd).max() / MF if np.abs(upd).max() > 0 else 1.0
            w = w + np.clip(E4M3.q(upd / s_) * s_, -MF * s_, MF * s_)
        elif acc_mode == 'store_fp8_acc_fp8':
            s_ = np.abs(upd).max() / MF if np.abs(upd).max() > 0 else 1.0
            uq = np.clip(E4M3.q(upd / s_) * s_, -MF * s_, MF * s_)
            w = E4M3.q((w + uq) / (np.abs(w + uq).max() / MF + 1e-30)) * (np.abs(w + uq).max() / MF + 1e-30) if np.abs(w + uq).max() > 0 else w + uq
    loss = float(np.mean((X @ w - y) ** 2))
    return loss
l32 = train_probe('fp32')
l_b = train_probe('store_fp8_acc_fp32')
l_a = train_probe('store_fp8_acc_fp8')
R['274'] = {'final_loss_fp32': l32, 'final_loss_store_fp8_acc_fp32': l_b,
            'final_loss_store_fp8_acc_fp8': l_a,
            'note': 'synthetic linear-regression probe, fixed seed/data; fp8-acc arm also requantises the weight vector each step (fp8 weight storage) - disclosed'}
losses = [train_probe('store_fp8_acc_fp32', order_seed=s) for s in range(8)]
R['275'] = {'final_losses_across_8_orders': losses, 'spread_max_minus_min': float(max(losses) - min(losses)),
            'spread_relative': float((max(losses) - min(losses)) / (np.mean(losses) + 1e-30))}
prog('#274/#275 done')

# ---------- #308: stochastic rounding vs stagnation ----------
w0 = np.float32(1.0)
ulp = float(np.spacing(w0))
found = {}
for frac in [0.5, 0.25, 0.1, 0.05, 0.01, 0.001]:
    upd = ulp * frac
    moved_rne = float(to_bf16(np.float64(w0) + upd) - np.float64(w0)) if False else float(np.float32(w0 + upd) - w0)
    # bf16 stagnation test proper: accumulate update into a bf16 copy of w
    wb = to_bf16(np.array([np.float64(w0)]))
    moved_bf16 = float(to_bf16(wb + upd)[0] - wb[0])
    sr_moves = 0
    r2 = np.random.default_rng(7)
    acc = wb.copy()
    for i in range(200):
        acc = to_bf16_sr(acc + upd, r2)
    sr_net = float(acc[0] - wb[0])
    found[str(frac)] = {'rne_bf16_net_movement': moved_bf16, 'sr_net_movement_over_200_updates': sr_net,
                        'expected_movement': 200 * upd}
R['308'] = {'ulp_at_1.0_bf16': ulp, 'by_update_fraction_of_ulp': found,
            'note': 'spacing() gives fp32 ulp; bf16 ulp at 1.0 is 2^-8=0.00390625 - fractions are of the bf16 ulp via the bf16 accumulate path (see code: upd scaled from fp32 spacing is wrong scale; recomputed below)'}
# redo cleanly with bf16 ulp
bf16_ulp = 2.0 ** -8
found2 = {}
for frac in [0.5, 0.25, 0.1, 0.01]:
    upd = bf16_ulp * frac
    wb = np.array([1.0])
    moved = float(to_bf16(wb + upd)[0] - 1.0)
    r2 = np.random.default_rng(7)
    acc = wb.copy()
    for i in range(400):
        acc = to_bf16_sr(acc + upd, r2)
    found2[str(frac)] = {'rne_single_update_movement': moved,
                         'sr_net_movement_over_400_updates': float(acc[0] - 1.0),
                         'expected_if_exact': 400 * upd}
R['308'] = {'bf16_ulp_at_1.0': bf16_ulp, 'by_update_fraction_of_bf16_ulp': found2}
prog('#308 done')

# ---------- #309: error feedback ----------
stream = rng.standard_normal((2000, 128)) * 0.01
target = stream.sum(axis=0)
def run_feedback(fb):
    acc = np.zeros(128); resid = np.zeros(128)
    s_ = np.abs(stream).max() / MF
    for i in range(stream.shape[0]):
        tot = stream[i] + (resid if fb else 0.0)
        q = np.clip(E4M3.q(tot / s_) * s_, -MF * s_, MF * s_)
        if fb: resid = tot - q
        acc = acc + q
    return acc
R['309'] = {'plain_fp8_storage_err': relerr(run_feedback(False), target),
            'error_feedback_err': relerr(run_feedback(True), target)}
prog('#309 done')

# ---------- #310: drift over steps ----------
r3 = np.random.default_rng(310)
w = np.zeros(512); w_ref = np.zeros(512)
for s in range(10000):
    upd = r3.standard_normal(512) * 0.001 + 0.0002  # small systematic component
    s_ = np.abs(upd).max() / MF
    uq = np.clip(E4M3.q(upd / s_) * s_, -MF * s_, MF * s_)
    w = w + uq
    w_ref = w_ref + upd
R['310'] = {'parameter_drift_relrms_after_10000_steps': relerr(w, w_ref),
            'mean_signed_drift': float(np.mean(w - w_ref)),
            'expected_systematic_drift_if_unbiased': 0.0}
prog('#310 done')

# ---------- #336: repeated accumulate-requantise cycles ----------
x = rng.standard_normal(4096)
inc = rng.standard_normal(4096) * 0.05
errs = {}
cur = x.copy()
for it in [1, 2, 4, 8, 16, 32, 64]:
    while len(errs) < 0: pass
    # advance from previous checkpoint
    target_it = it
    # recompute cleanly per checkpoint for independence
    c = x.copy(); refc = x.copy()
    for i in range(target_it):
        refc = refc + inc
        s_ = np.abs(c + inc).max() / MF
        c = np.clip(E4M3.q((c + inc) / s_) * s_, -MF * s_, MF * s_)
    errs[str(it)] = relerr(c, refc)
xs = np.log([1, 2, 4, 8, 16, 32, 64]); ys = np.log([errs[str(i)] for i in [1, 2, 4, 8, 16, 32, 64]])
R['336'] = {'err_by_iteration': errs, 'fitted_growth_exponent': float(np.polyfit(xs, ys, 1)[0]),
            'note': 'exponent ~0.5 = random-walk compounding; ~1 = linear/systematic; >1 geometric'}
prog('#336 done')

prog('ACCUM LAB3 DONE')
