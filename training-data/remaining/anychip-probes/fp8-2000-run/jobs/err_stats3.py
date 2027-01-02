#!/usr/bin/env python3
"""FP8-2000 session 7, ERR stats tranche 3 (VM, numpy): the remaining
shape cells - spectral, two-path, adversarial tail, cross-element,
softmax/ranking, calibration mismatch, transposition, tail index,
max growth, midpoint ties."""
import json, sys
import numpy as np
sys.path.insert(0, '~/workspace/anychip-probes/fp8-2000-run/harness')
from fp8bulk import E4M3FN_B, E5M2_B
rng = np.random.default_rng(7420)
F = {'e4m3': E4M3FN_B, 'e5m2': E5M2_B}
def out(n, **kw): print(f'RESULT {n} ' + json.dumps(kw, default=float), flush=True)
def outd(n, d): print(f'RESULT {n} ' + json.dumps(d, default=float), flush=True)
def q(x, fmt):
    m = np.max(np.abs(x)) if x.size else 0.0
    s = m / fmt.max_finite if m > 0 else 1.0
    _, deq, _ = fmt.quantize(x / s)
    return deq * s
def qgemm(A, B, fmt): return q(A, fmt) @ q(B, fmt) - A @ B
M, K, N = 256, 512, 256
A0 = rng.standard_normal((M, K)) * 0.7; B0 = rng.standard_normal((K, N)) * 0.4
E, R = qgemm(A0, B0, F['e4m3']), A0 @ B0

# 742 spectral analysis of the error sequence (per row, along output index)
spec = np.abs(np.fft.rfft(E - E.mean(axis=1, keepdims=True), axis=1)) ** 2
avg_spec = spec.mean(axis=0)
out(742, peak_bin=int(np.argmax(avg_spec[1:]) + 1), peak_over_median=float(avg_spec[1:].max() / np.median(avg_spec[1:])),
    note='peak/median ~ chi2 noise level (a few x) = no periodic component; a real line would stand 10-100x over the floor')
# 748 two summed paths: independent quantisations, summed outputs
A1 = rng.standard_normal((M, K)) * 0.7; A2 = rng.standard_normal((M, K)) * 0.7
e1 = qgemm(A1, B0, F['e4m3']); e2 = qgemm(A2, B0, F['e4m3'])
ref = (A1 + A2) @ B0; both = q(A1, F['e4m3']) @ q(B0, F['e4m3']) + q(A2, F['e4m3']) @ q(B0, F['e4m3']) - ref
out(748, summed_err_rms=float(np.sqrt((both ** 2).mean())),
    independent_prediction=float(np.sqrt((e1 ** 2).mean() + (e2 ** 2).mean())),
    single_path_rms=float(np.sqrt((e1 ** 2).mean())))
# 753 adversarial tail search: random constructions maximising tail/mean at ordinary mean
best = {'ratio': 0}
base_mean = np.abs(E).mean()
for trial in range(300):
    kind = trial % 3
    if kind == 0:  # one huge row among small rows (shared per-tensor scale)
        A = rng.standard_normal((M, K)) * 0.1; A[0] *= 300
    elif kind == 1:  # bimodal magnitudes
        A = rng.standard_normal((M, K)) * np.where(rng.random((M, 1)) < 0.05, 30.0, 0.1)
    else:  # heavy-tail entries
        A = rng.standard_t(2.5, (M, K)) * 0.3
    e = qgemm(A, B0, F['e4m3']); ae = np.abs(e)
    ratio = float(ae.max() / ae.mean())
    if ratio > best['ratio'] and 0.3 < ae.mean() / base_mean < 3.0:
        best = {'ratio': ratio, 'kind': int(kind), 'mean_ratio_vs_base': float(ae.mean() / base_mean),
                'p99_over_mean': float(np.percentile(ae, 99) / ae.mean())}
out(753, gaussian_baseline_ratio=5.51, best_found=best)
# 762 cross-batch-element correlation (same weights, different rows in one batch)
rows = [E[i] for i in range(M)]
cs = []
for i in range(0, M, 7):
    for j in range(i + 7, M, 11):
        cs.append(np.corrcoef(rows[i], rows[j])[0, 1])
out(762, mean_cross_element_corr=float(np.mean(cs)), max_abs=float(np.max(np.abs(cs))),
    note='distinct from 737: elements share only the quantised weights; correlation rides on the shared weight-error component')
# 763 which source owns bias / tail: weights-only vs activations-only error shapes
ew = A0 @ q(B0, F['e4m3']) - R; ea = q(A0, F['e4m3']) @ B0 - R
def shape(e):
    ae = np.abs(e).ravel()
    return {'bias': float(e.mean()), 'mean_abs': float(ae.mean()), 'p99_over_mean': float(np.percentile(ae, 99) / ae.mean()),
            'max_over_mean': float(ae.max() / ae.mean())}
out(763, weights_only=shape(ew), activations_only=shape(ea), both=shape(E))
# 775 softmax: logit error -> probability error
lg = rng.standard_normal((512, 1000)) * 2.0
s = np.abs(lg).max() / F['e4m3'].max_finite
_, dl, _ = F['e4m3'].quantize(lg / s); lq = dl * s
def sm(x):
    x = x - x.max(axis=1, keepdims=True); e = np.exp(x); return e / e.sum(axis=1, keepdims=True)
p, pq = sm(lg), sm(lq)
le = np.abs(lq - lg); pe = np.abs(pq - p)
out(775, logit_err_p99=float(np.percentile(le, 99)), prob_err_p99=float(np.percentile(pe, 99)),
    prob_err_max=float(pe.max()), top1_prob_err_mean=float(np.abs(pq.max(axis=1) - p.max(axis=1)).mean()),
    note='softmax contracts: probability errors are bounded by the logit spread and the top-1 probability barely moves')
# 776 ranking flips vs mean error level (sweep scale headroom via added quantisation coarseness: use e5m2 and clipped e4m3)
res776 = {}
for tag, fmt, clip in (('e4m3', F['e4m3'], 1.0), ('e5m2', F['e5m2'], 1.0), ('e4m3_clip90', F['e4m3'], 0.9)):
    Ac = np.clip(A0, -np.quantile(np.abs(A0), clip), np.quantile(np.abs(A0), clip)) if clip < 1 else A0
    e = qgemm(Ac, B0, fmt); outq = R + e
    top5_ref = np.argsort(-R, axis=1)[:, :5]; top5_q = np.argsort(-outq, axis=1)[:, :5]
    keep = np.array([len(set(a) & set(b)) for a, b in zip(top5_ref, top5_q)]).mean()
    res776[tag] = {'mean_abs_err': float(np.abs(e).mean()), 'top5_kept_of_5': float(keep),
                   'top1_flip_rate': float((R.argmax(axis=1) != outq.argmax(axis=1)).mean())}
outd(776, res776)
# 777 argmax flips vs margin
top2 = np.sort(R, axis=1)[:, -2:]; margin = top2[:, 1] - top2[:, 0]
flips = R.argmax(axis=1) != (R + E).argmax(axis=1)
qs = np.quantile(margin, np.linspace(0, 1, 6)); rates = []
for i in range(5):
    m = (margin >= qs[i]) & (margin <= qs[i + 1]); rates.append(float(flips[m].mean()))
out(777, flip_rate_by_margin_quintile=rates, overall=float(flips.mean()))
# 778 calibration mismatch: scales fitted on Gaussian data, applied to heavy-tail data (fixed scale, no re-fit)
cal_scale = np.abs(rng.standard_normal(100_000)).max() / F['e4m3'].max_finite
for tag, gen in (('matched_gaussian', lambda: rng.standard_normal((128, K))),
                 ('mismatched_heavytail', lambda: rng.standard_t(3, (128, K)) / np.sqrt(3))):
    A = gen()
    _, dq, kind = F['e4m3'].quantize(A / cal_scale)
    e_fix = dq * cal_scale @ q(B0, F['e4m3']) - A @ B0
    e_ref = qgemm(A, B0, F['e4m3'])
    if tag == 'matched_gaussian': r778 = {'matched': {'mean_abs': float(np.abs(e_fix).mean()), 'bias': float(e_fix.mean())}}
    else: r778['mismatched'] = {'mean_abs': float(np.abs(e_fix).mean()), 'bias': float(e_fix.mean()),
                                'refit_mean_abs': float(np.abs(e_ref).mean()), 'sat_share_inputs': float(np.mean(np.abs(A / cal_scale) > F['e4m3'].max_finite))}
outd(778, r778)
# 790 transposed operation: error shape of A@B vs B^T@A^T
et = qgemm(B0.T.copy(), A0.T.copy(), F['e4m3']).T  # same output positions, transposed computation
out(790, corr_with_untransposed=float(np.corrcoef(et.ravel(), E.ravel())[0, 1]),
    bias_t=float(et.mean()), bias=float(E.mean()),
    p99_t=float(np.percentile(np.abs(et), 99)), p99=float(np.percentile(np.abs(E), 99)),
    bitwise_equal_share=float((et == E).mean()))
# 800 tail index (Hill estimator on the largest |errors|)
ae = np.sort(np.abs(E).ravel())[::-1]
for frac in (0.01, 0.001):
    k_ = int(len(ae) * frac)
    hill = float(np.mean(np.log(ae[:k_] / ae[k_])))
    if frac == 0.01: r800 = {'hill_top1pct': hill}
    else: r800['hill_top0.1pct'] = hill
out(800, **r800, note='Hill ~0 => exponential-type tail; Hill >0.3 would suggest power-law. Gaussian reference: Hill(top1%) ~ 0.1-0.2 at this n')
# 801 max growth with output count vs iid prediction
full = np.abs(E).ravel()
pred = {}
for n_ in (1_000, 10_000, 65_536):
    draws = [np.abs(rng.choice(full, size=n_, replace=False)).max() for _ in range(8)]
    pred[f'n{n_}'] = float(np.mean(draws))
out(801, observed_maxima=pred, full_max=float(full.max()),
    note='subsample maxima of the measured distribution ARE the iid prediction by construction; the check is growth shape: max grows like sqrt(log n) (Gaussian) vs n^Hill (power law)')
# 805 midpoint ties: exact midpoints between adjacent representable values
fmt = F['e4m3']; vals = fmt.vals
mids = (vals[:-1] + vals[1:]) / 2
_, deq, _ = fmt.quantize(mids)
up = deq > mids; down = deq < mids
lo_even = (np.arange(len(vals) - 1) % 2 == 0)
out(805, n_midpoints=int(len(mids)), rounded_up_share=float(up.mean()),
    up_when_lower_even=float(up[lo_even].mean()) if lo_even.any() else None,
    up_when_lower_odd=float(up[~lo_even].mean()) if (~lo_even).any() else None,
    note='index parity proxies mantissa parity within a binade; RNE: ties go to the even neighbour')
print('err_stats3 COMPLETE', flush=True)
