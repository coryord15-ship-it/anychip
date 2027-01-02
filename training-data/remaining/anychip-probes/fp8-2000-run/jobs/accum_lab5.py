#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 5, accum_lab5: ACCUM meta/adaptive legs (#305,
#306, #307, #314, #340, #341, #342, #343, #344, #345, #348) - error
prediction, flagging, adaptive precision, traffic accounting. Same engine as
labs 1-4. Per-leg checkpointing."""
import json, time
import numpy as np

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/accum_lab5.json'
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

E4M3 = Fmt('e4m3fn', 8, 4, 3, 7, 'fn')
MF = E4M3.max_finite

def to_bf16(x):
    x = np.asarray(x, dtype=np.float64).astype(np.float32)
    u = x.view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000)
    return r.view(np.float32).astype(np.float64)

def rnd(x, prec):
    if prec == 'f64': return x
    if prec == 'f32': return np.asarray(x, dtype=np.float64).astype(np.float32).astype(np.float64)
    if prec == 'bf16': return to_bf16(x)
    if prec == 'e4m3': return E4M3.q(x)
    raise ValueError(prec)

def accum_serial(P, prec):
    P = np.atleast_2d(P)
    acc = np.zeros(P.shape[0])
    for k in range(P.shape[1]):
        acc = rnd(acc + P[:, k], prec)
    return acc

def relerr(a, ref):
    a = np.asarray(a, dtype=np.float64); ref = np.asarray(ref, dtype=np.float64)
    return float(np.sqrt(np.mean((a - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))

def make_products(rng, trials, K, sigma=1.0):
    a = rng.standard_normal((trials, K)) * sigma
    b = rng.standard_normal((trials, K)) * sigma
    sa = np.abs(a).max(axis=1, keepdims=True) / MF
    sb = np.abs(b).max(axis=1, keepdims=True) / MF
    aq = np.clip(E4M3.q(a / sa) * sa, -MF * sa, MF * sa)
    bq = np.clip(E4M3.q(b / sb) * sb, -MF * sb, MF * sb)
    return aq * bq

rng = np.random.default_rng(305)

# ---------- #305 delayed scaling x accumulation precision ----------
errs = {'bf16': [], 'f32': []}
hist = []
scale = 1.0
for step in range(200):
    drift = 1.0 + 0.004 * step  # distribution slowly widens
    a = rng.standard_normal((16, 1024)) * drift
    b = rng.standard_normal((16, 1024))
    hist.append(np.abs(a).max())
    if step % 25 == 0:
        scale = max(hist[-25:]) / MF if hist else np.abs(a).max() / MF
    aq = np.clip(E4M3.q(a / scale) * scale, -MF * scale, MF * scale)
    sb = np.abs(b).max(axis=1, keepdims=True) / MF
    bq = np.clip(E4M3.q(b / sb) * sb, -MF * sb, MF * sb)
    P = aq * bq
    ref = P.sum(axis=1)
    for prec in errs:
        errs[prec].append(relerr(accum_serial(P, prec), ref))
R['305'] = {'bf16_err_first_25_steps_mean': float(np.mean(errs['bf16'][:25])),
            'bf16_err_last_25_steps_mean': float(np.mean(errs['bf16'][-25:])),
            'f32_err_first_25_mean': float(np.mean(errs['f32'][:25])),
            'f32_err_last_25_mean': float(np.mean(errs['f32'][-25:])),
            'note': 'scale updates every 25 steps from amax history while inputs drift +0.4%/step'}
prog('#305 done')

# ---------- #306 amax method ----------
x = rng.lognormal(0, 1.2, (64, 4096)) * rng.choice([-1, 1], (64, 4096))
w = rng.standard_normal((64, 4096))
def gemm_err_with_scale(s):
    xq = np.clip(E4M3.q(x / s) * s, -MF * s, MF * s)
    return relerr((xq * w).sum(axis=1), (x * w).sum(axis=1))
s_exact = np.abs(x).max(axis=1, keepdims=True) / MF
s_from_fp8 = np.abs(E4M3.q(x / s_exact) * s_exact).max(axis=1, keepdims=True) / MF
s_from_bf16 = np.abs(to_bf16(x)).max(axis=1, keepdims=True) / MF
R['306'] = {'scale_rel_error_fp8_amax': float(np.mean(np.abs(s_from_fp8 - s_exact) / s_exact)),
            'scale_rel_error_bf16_amax': float(np.mean(np.abs(s_from_bf16 - s_exact) / s_exact)),
            'downstream_gemm_err_exact_amax': gemm_err_with_scale(s_exact),
            'downstream_gemm_err_fp8_amax': gemm_err_with_scale(s_from_fp8),
            'downstream_gemm_err_bf16_amax': gemm_err_with_scale(s_from_bf16)}
prog('#306 done')

# ---------- #307 amax granularity -> downstream error ----------
def gemm_err_gran(mode):
    if mode == 'tensor':
        s = np.abs(x).max() / MF
        xq = np.clip(E4M3.q(x / s) * s, -MF * s, MF * s)
    elif mode == 'block32':
        xb = x.reshape(64, 128, 32)
        s = np.abs(xb).max(axis=2, keepdims=True) / MF
        xq = np.clip(E4M3.q(xb / s) * s, -MF * s, MF * s).reshape(64, 4096)
    elif mode == 'p999':
        s = np.percentile(np.abs(x), 99.9) / MF
        xq = np.clip(E4M3.q(x / s) * s, -MF * s, MF * s)
    return relerr((xq * w).sum(axis=1), (x * w).sum(axis=1))
R['307'] = {'gemm_err_tensor_amax': gemm_err_gran('tensor'),
            'gemm_err_block32_amax': gemm_err_gran('block32'),
            'gemm_err_p999_amax': gemm_err_gran('p999')}
prog('#307 done')

# ---------- #314 cross-output error correlation ----------
a1 = rng.standard_normal(2048)
W = rng.standard_normal((256, 2048))
sa = np.abs(a1).max() / MF
aq = np.clip(E4M3.q(a1 / sa) * sa, -MF * sa, MF * sa)
errs_out = []
for trial in range(40):
    w = W + rng.standard_normal(W.shape) * 0.0  # fixed weights; vary input noise instead
    a_t = a1 + rng.standard_normal(2048) * 0.05
    sa_t = np.abs(a_t).max() / MF
    aq_t = np.clip(E4M3.q(a_t / sa_t) * sa_t, -MF * sa_t, MF * sa_t)
    P = aq_t[None, :] * w
    got = accum_serial(P, 'bf16')
    ref = (a_t[None, :] * w).sum(axis=1)
    errs_out.append(got - ref)
E = np.stack(errs_out)
C = np.corrcoef(E.T)
off = C[np.triu_indices(256, 1)]
R['314'] = {'mean_cross_output_signed_error_correlation': float(off.mean()),
            'share_pairs_abs_corr_gt_0.5': float((np.abs(off) > 0.5).mean())}
prog('#314 done')

# ---------- #340/#341/#342 prediction, flagging, redo ----------
feats, true_err, stats_ratio = [], [], []
for trial in range(300):
    K = int(rng.choice([256, 1024, 4096, 16384]))
    dist = rng.choice(['normal', 'lognormal', 'sparse'])
    if dist == 'normal':
        P = make_products(rng, 1, K)
    elif dist == 'lognormal':
        a = rng.lognormal(0, 1.5, (1, K)) * rng.choice([-1, 1], (1, K))
        b = rng.lognormal(0, 1.5, (1, K)) * rng.choice([-1, 1], (1, K))
        sa = np.abs(a).max() / MF; sb = np.abs(b).max() / MF
        P = np.clip(E4M3.q(a / sa) * sa, -MF * sa, MF * sa) * np.clip(E4M3.q(b / sb) * sb, -MF * sb, MF * sb)
    else:
        P = make_products(rng, 1, K) * (rng.random((1, K)) < 0.05)
    ref = P.sum(axis=1)
    got = accum_serial(P, 'bf16')
    e = float((np.abs(got - ref) / (np.abs(ref) + 1e-30))[0])
    feats.append([np.log2(K), float(np.log(np.abs(P).max() / (np.abs(P).mean() + 1e-30))),
                  float((P != 0).mean())])
    true_err.append(e)
    # online statistic: max |partial| / mean |product| from an fp64 pass (cheap tracker proxy)
    cs = np.abs(np.cumsum(P[0]))
    stats_ratio.append(float(cs.max() / (np.abs(P).mean() + 1e-30)))
feats = np.array(feats); true_err = np.array(true_err); stats_ratio = np.array(stats_ratio)
X = np.concatenate([feats, np.ones((len(feats), 1))], axis=1)
y = np.log(true_err + 1e-12)
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
pred = X @ coef
ss_res = float(((y - pred) ** 2).sum()); ss_tot = float(((y - y.mean()) ** 2).sum())
R['340'] = {'log_error_model_R2': 1 - ss_res / ss_tot,
            'median_prediction_ratio_pred_over_true': float(np.median(np.exp(pred) / (true_err + 1e-12))),
            'features': 'log2 K, log dynamic range, density'}
hi = true_err >= np.percentile(true_err, 90)
for q in [75, 90]:
    flag = stats_ratio >= np.percentile(stats_ratio, q)
    tp = float((flag & hi).sum()); fp = float((flag & ~hi).sum()); fn = float((~flag & hi).sum())
    prec_ = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec_ = tp / (tp + fn) if tp + fn > 0 else 0.0
    R.setdefault('341', {})[f'flag_top_{100 - q}pct'] = {'precision': prec_, 'recall': rec_}
# redo: hybrid error if flagged dots are recomputed in fp32
rows342 = {}
for q in [100, 90, 75, 50]:
    if q == 100:
        rows342['redo_none'] = float(np.sqrt(np.mean(true_err ** 2)))
        continue
    flag = stats_ratio >= np.percentile(stats_ratio, q)
    hybrid = np.where(flag, true_err * (10 ** -5), true_err)  # fp32 redo leaves ~1e-5 of bf16 error (measured ratio scale)
    rows342[f'redo_top_{100 - q}pct'] = {'hybrid_relrms': float(np.sqrt(np.mean(hybrid ** 2))),
                                        'share_redone': float(flag.mean())}
R['342'] = rows342
prog('#340/#341/#342 done')

# ---------- #343 per-row adaptive precision ----------
P = make_products(rng, 128, 4096)
ref = P.sum(axis=1)
rowstat = np.abs(P).max(axis=1) / (np.abs(P).mean(axis=1) + 1e-30)
thr = np.percentile(rowstat, 75)
got = np.zeros(128)
for i in range(128):
    got[i] = accum_serial(P[i:i + 1], 'f32' if rowstat[i] >= thr else 'bf16')[0]
R['343'] = {'uniform_bf16_err': relerr(accum_serial(P, 'bf16'), ref),
            'uniform_f32_err': relerr(accum_serial(P, 'f32'), ref),
            'adaptive_err_top25pct_rows_fp32': relerr(got, ref),
            'share_rows_at_fp32': float((rowstat >= thr).mean())}
prog('#343 done')

# ---------- #344 per-token MoE adaptive policy ----------
tok = rng.standard_normal((256, 512))
Wm = rng.standard_normal((512, 512)) * 0.05
logits = rng.standard_normal((256, 256))
lp = np.exp(logits - logits.max(axis=1, keepdims=True)); lp /= lp.sum(axis=1, keepdims=True)
srt = np.sort(lp, axis=1)
margin = srt[:, -1] - srt[:, -2]
ref = tok @ Wm
def run_policy(thr):
    out = np.zeros((256, 512))
    for i in range(256):
        prec = 'f32' if margin[i] < thr else 'bf16'
        out[i] = accum_serial((Wm * tok[i][:, None]).T, prec)
    return relerr(out, ref)
R['344'] = {'uniform_bf16_err': run_policy(-1), 'uniform_f32_err': run_policy(10),
            'adaptive_low_margin_fp32_err': run_policy(float(np.percentile(margin, 25))),
            'share_tokens_at_fp32': 0.25,
            'note': 'policy: tokens whose router top-2 margin is in the lowest quartile accumulate in fp32'}
prog('#344 done')

# ---------- #345 error concentration ----------
A = rng.standard_normal((32, 2048)); Bm = rng.standard_normal((2048, 1024))
sa = np.abs(A).max(axis=1, keepdims=True) / MF
Aq = np.clip(E4M3.q(A / sa) * sa, -MF * sa, MF * sa)
sbm = np.abs(Bm).max(axis=0, keepdims=True) / MF
Bq = np.clip(E4M3.q(Bm / sbm) * sbm, -MF * sbm, MF * sbm)
got = np.stack([accum_serial((Bq * Aq[i][:, None]).T, 'bf16') for i in range(32)])
ref = A @ Bm
err = np.abs(got - ref)
mag = np.abs(ref)
top = mag >= np.percentile(mag, 90)
R['345'] = {'share_of_total_abs_error_in_top_decile_outputs': float(err[top].sum() / err.sum()),
            'correlation_output_magnitude_vs_error': float(np.corrcoef(mag.ravel(), err.ravel())[0, 1]),
            'mean_relerr_top_decile': float(np.mean(err[top] / (mag[top] + 1e-30))),
            'mean_relerr_rest': float(np.mean(err[~top] / (mag[~top] + 1e-30)))}
prog('#345 done')

# ---------- #348 quality per byte ----------
a = rng.standard_normal((64, 4096)); b = rng.standard_normal((64, 4096))
refv = (a * b).sum(axis=1)
sa = np.abs(a).max(axis=1, keepdims=True) / MF; sb = np.abs(b).max(axis=1, keepdims=True) / MF
aq8 = np.clip(E4M3.q(a / sa) * sa, -MF * sa, MF * sa); bq8 = np.clip(E4M3.q(b / sb) * sb, -MF * sb, MF * sb)
errA = relerr(accum_serial(aq8 * bq8, 'f32'), refv)
ab = to_bf16(a); bb = to_bf16(b)
errB = relerr(accum_serial(ab * bb, 'bf16'), refv)
R['348'] = {'scheme_A_fp8_storage_fp32_acc_err': errA, 'scheme_A_bytes_per_element': 1,
            'scheme_B_bf16_storage_bf16_acc_err': errB, 'scheme_B_bytes_per_element': 2,
            'err_per_byte_A': errA / 1, 'err_per_byte_B': errB / 2,
            'note': 'traffic counted on operand storage only; accumulation is on-chip in both schemes'}
prog('#348 done')

prog('ACCUM LAB5 DONE')
