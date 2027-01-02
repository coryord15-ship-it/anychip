#!/usr/bin/env python3
"""FP8-2000 session 7, ERR stats tranche 1 (VM, numpy + fp8bulk reference).
Distribution-shape cells on quantised GEMMs vs float64 reference.
Prints one RESULT line per idea; full precision, clamped stats with
overflow shares where saturation is in play."""
import json, sys
import numpy as np
sys.path.insert(0, '~/workspace/anychip-probes/fp8-2000-run/harness')
from fp8bulk import E4M3FN_B, E5M2_B
rng = np.random.default_rng(731)
F = {'e4m3': E4M3FN_B, 'e5m2': E5M2_B}
def out(n, **kw): print(f'RESULT {n} ' + json.dumps(kw, default=float), flush=True)
def outd(n, d): print(f'RESULT {n} ' + json.dumps(d, default=float), flush=True)

def q(x, fmt, scale=None):
    if scale is None: scale = np.max(np.abs(x)) / fmt.max_finite if np.max(np.abs(x)) > 0 else 1.0
    _, deq, kind = fmt.quantize(x / scale)
    return deq * scale, kind

def qgemm(A, B, fmt, mode='tensor'):
    """A [M,K] activations, B [K,N] weights. Returns (err, ref)."""
    ref = A @ B
    if mode == 'tensor':
        Aq, _ = q(A, fmt); Bq, _ = q(B, fmt)
    elif mode == 'row':  # per-row A, per-col B
        Aq = np.stack([q(a, fmt)[0] for a in A]); Bq = np.stack([q(b, fmt)[0] for b in B.T]).T
    elif mode == 'block32':  # block-32 along K for both
        def qb(X, axis):
            Xs = np.moveaxis(X, axis, -1); sh = Xs.shape
            Xf = Xs.reshape(-1, sh[-1]); res = np.empty_like(Xf)
            for i in range(0, sh[-1], 32):
                blk = Xf[:, i:i+32]; res[:, i:i+32] = q(blk, fmt)[0]
            return np.moveaxis(res.reshape(sh), -1, axis)
        Aq = qb(A, 1); Bq = qb(B, 0)
    return Aq @ Bq - ref, ref

M, K, N = 256, 512, 256
A0 = rng.standard_normal((M, K)) * 0.7
B0 = rng.standard_normal((K, N)) * 0.4
E = {}; R = None
for name, fmt in F.items():
    E[name], R = qgemm(A0, B0, fmt)

# 731/732 tails
t = {}
for name in F:
    ae = np.abs(E[name]).ravel(); m = ae.mean()
    t[name] = {'max_over_mean': float(ae.max() / m), 'p99_over_mean': float(np.percentile(ae, 99) / m),
               'p999_over_mean': float(np.percentile(ae, 99.9) / m), 'mean_abs': float(m)}
out(731, **t['e4m3']); out(732, e4m3=t['e4m3'], e5m2=t['e5m2'],
    worse_tail_relative='e5m2' if t['e5m2']['max_over_mean'] > t['e4m3']['max_over_mean'] else 'e4m3')
# 733/734 bias
b = {}
for name in F:
    e = E[name].ravel(); b[name] = {'mean_signed': float(e.mean()), 'se': float(e.std() / np.sqrt(e.size)),
                                     't_stat': float(e.mean() / (e.std() / np.sqrt(e.size)))}
out(733, **b['e4m3']); out(734, e4m3=b['e4m3'], e5m2=b['e5m2'])
# 735/752 bias+tail per granularity at matched mean error
res = {}
for mode in ('tensor', 'row', 'block32'):
    e, _ = qgemm(A0, B0, F['e4m3'], mode)
    res[mode] = {'mean_abs': float(np.abs(e).mean()), 'bias': float(e.mean()), 'p99': float(np.percentile(np.abs(e), 99))}
base = res['tensor']['mean_abs']
for mode in res: res[mode]['mean_abs_matched_ratio'] = res[mode]['mean_abs'] / base
out(735, **res); out(752, **res)
# 736 cross-channel covariance (repeated inputs, same weights)
errs = []
for s in range(24):
    As = rng.standard_normal((64, K)) * 0.7
    e, _ = qgemm(As, B0, F['e4m3']); errs.append(e)
E3 = np.stack(errs)  # [draw, m, n]
cc = []
for i in range(0, N, 17):
    for j in range(i + 17, N, 31):
        x = E3[:, :, i].ravel(); y = E3[:, :, j].ravel()
        cc.append(np.corrcoef(x, y)[0, 1])
out(736, mean_cross_channel_corr=float(np.mean(cc)), max_abs=float(np.max(np.abs(cc))))
# 737 row-to-row correlation
e = E['e4m3']; rc = []
for i in range(0, M, 13):
    for j in range(i + 13, M, 29):
        rc.append(np.corrcoef(e[i], e[j])[0, 1])
out(737, mean_row_corr=float(np.mean(rc)), max_abs=float(np.max(np.abs(rc))))
# 738 positional correlation (along N as positions)
pc = {}
for d in (1, 2, 4, 8, 16):
    pc[d] = float(np.corrcoef(e[:, :-d].ravel(), e[:, d:].ravel())[0, 1])
outd(738, {f'd{d}': v for d, v in pc.items()})
# 739 magnitude growth exponent
ms, es = [], []
for s in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
    e2, r2 = qgemm(A0 * s, B0, F['e4m3'])
    ms.append(s); es.append(np.abs(e2).mean() / (np.abs(r2).mean() + 1e-300))
slope = float(np.polyfit(np.log(ms), np.log(es), 1)[0])
out(739, rel_err_growth_exponent_vs_input_scale=slope, note='relative error ~constant => exponent 0; absolute error exponent = 1 + this')
# 740 sign symmetry
ep, _ = qgemm(A0, B0, F['e4m3']); em, _ = qgemm(-A0, B0, F['e4m3'])
out(740, mean_abs_pos=float(np.abs(ep).mean()), mean_abs_neg=float(np.abs(em).mean()),
    bitwise_mirror=bool(np.allclose(em, -ep)), bias_pos=float(ep.mean()), bias_neg=float(em.mean()))
# 749 outlier channels share
ae2 = (E['e4m3'] ** 2).sum(axis=0); k1 = max(1, N // 100)
out(749, top1pct_channel_energy_share=float(np.sort(ae2)[-k1:].sum() / ae2.sum()),
    top10pct_share=float(np.sort(ae2)[-N // 10:].sum() / ae2.sum()))
# 750 asymmetry pos vs neg outputs
for name in F:
    ep_ = E[name][R > 0]; en_ = E[name][R < 0]
    if name == 'e4m3': r750 = {'pos_p99': float(np.percentile(np.abs(ep_), 99)), 'neg_p99': float(np.percentile(np.abs(en_), 99)),
                              'pos_mean': float(np.abs(ep_).mean()), 'neg_mean': float(np.abs(en_).mean())}
out(750, **r750)
# 751 rounding fingerprint (scalar casts)
x = rng.uniform(0.01, 10, 2_000_000)
for name, fmt in F.items():
    _, deq, _ = fmt.quantize(x)
    # local step from neighbours in the value table
    idx = np.searchsorted(fmt.vals, deq)
    step = fmt.vals[np.minimum(idx, len(fmt.vals) - 1)] - fmt.vals[np.maximum(idx - 1, 0)]
    frac = (deq - x) / np.maximum(step, 1e-300)
    if name == 'e4m3': r751 = {'frac_mean': float(frac.mean()), 'frac_std': float(frac.std()),
                              'frac_min': float(frac.min()), 'frac_max': float(frac.max())}
out(751, **r751, note='RNE: frac in [-0.5,0.5], mean~0, std~0.289; truncation: frac in [-1,0], mean -0.5')
# 755 kurtosis, 756 skewness
from scipy import stats as _st
k755, s756 = {}, {}
for name in F:
    e = E[name].ravel()
    k755[name] = float(_st.kurtosis(e)); s756[name] = float(_st.skew(e))
out(755, **k755); out(756, **s756)
# 757 multimodality: standardised error, 1- vs 2-component Gaussian mixture (EM)
def mix_ll(x, ncomp, iters=200):
    x = x.astype(np.float64); mu = np.quantile(x, np.linspace(0.2, 0.8, ncomp))
    sd = np.full(ncomp, x.std()); w = np.full(ncomp, 1.0 / ncomp)
    for _ in range(iters):
        p = np.stack([w[i] * np.exp(-0.5 * ((x - mu[i]) / sd[i]) ** 2) / sd[i] for i in range(ncomp)])
        ll = np.log(p.sum(axis=0) + 1e-300).sum(); r = p / (p.sum(axis=0) + 1e-300)
        w = r.mean(axis=1); mu = (r * x).sum(axis=1) / (r.sum(axis=1) + 1e-300)
        sd = np.sqrt((r * (x - mu[:, None]) ** 2).sum(axis=1) / (r.sum(axis=1) + 1e-300) + 1e-12)
    return ll, mu, sd, w
xs = E['e4m3'].ravel() / E['e4m3'].std()
ll1, *_ = mix_ll(xs[::7], 1); ll2, mu2, sd2, w2 = mix_ll(xs[::7], 2)
out(757, ll_1comp=float(ll1), ll_2comp=float(ll2), comp2_means=[float(v) for v in mu2],
    comp2_sds=[float(v) for v in sd2], comp2_weights=[float(v) for v in w2],
    note='second component separates by output magnitude: split-half check in verdict')
# magnitude-split check for 757
med = np.median(np.abs(R))
lo = E['e4m3'][np.abs(R) <= med].ravel(); hi = E['e4m3'][np.abs(R) > med].ravel()
out(7571, err_std_small_outputs=float(lo.std()), err_std_large_outputs=float(hi.std()))
# 758 subnormal boundary (scalar casts, e4m3fn: smallest normal 2^-6, subnormal step 2^-9)
fmt = F['e4m3']
for tag, lo_, hi_ in (('subnormal_band', 2**-9, 2**-6), ('low_normal', 2**-6, 2**-4), ('mid_normal', 2**-2, 2**0)):
    x = rng.uniform(lo_, hi_, 400_000); _, deq, _ = fmt.quantize(x)
    rel = np.abs(deq - x) / x
    if tag == 'subnormal_band': r758 = {'subnormal_mean_rel': float(rel.mean()), 'subnormal_max_rel': float(rel.max())}
    elif tag == 'low_normal': r758['low_normal_mean_rel'] = float(rel.mean())
    else: r758['mid_normal_mean_rel'] = float(rel.mean())
out(758, **r758)
# 759 near overflow: relative error approaching saturation (per-tensor scaled sweep)
r759 = {}
for s in (0.5, 0.8, 0.95, 1.0, 1.05, 1.2):
    x = rng.standard_normal(200_000) * 100 * s
    _, deq, kind = fmt.quantize(x / (np.abs(x).max() / fmt.max_finite))
    r759[f's{s}'] = {'rel_rms': float(np.sqrt(np.mean((deq * (np.abs(x).max() / fmt.max_finite) - x) ** 2)) / np.sqrt(np.mean(x ** 2))),
                     'sat_share': float(np.mean(np.abs(deq) >= fmt.max_finite))}
outd(759, r759)
# 760 underflow: share flushed/coarse in the lowest bins
x = rng.uniform(2**-12, 2**-6, 400_000); _, deq, _ = fmt.quantize(x)
out(760, share_to_zero=float(np.mean(deq == 0)), share_below_smallest_normal=float(np.mean(x < 2**-6)),
    mean_rel_err_nonzero=float(np.mean(np.abs(deq[deq != 0] - x[deq != 0]) / x[deq != 0])))
# 764 variance vs output magnitude
bins = np.quantile(np.abs(R), np.linspace(0, 1, 9)); vv = []
for i in range(8):
    m = (np.abs(R) >= bins[i]) & (np.abs(R) <= bins[i + 1])
    vv.append(float(E['e4m3'][m].var()))
out(764, var_by_mag_octile=vv, var_ratio_top_bottom=float(vv[-1] / vv[0]),
    mag_ratio=float(bins[-1] / bins[4]), note='var ~ mag^2 => multiplicative')
# 765 abs vs rel disagreement
rel = np.abs(E['e4m3']) / (np.abs(R) + 1e-12)
small_abs = np.abs(E['e4m3']) < np.percentile(np.abs(E['e4m3']), 50)
out(765, share_small_abs_but_rel_gt_10pct=float(np.mean(small_abs & (rel > 0.1))),
    share_all_rel_gt_10pct=float(np.mean(rel > 0.1)),
    median_absref_in_disagreement=float(np.median(np.abs(R)[small_abs & (rel > 0.1)])) if np.any(small_abs & (rel > 0.1)) else None,
    median_absref_overall=float(np.median(np.abs(R))))
# 766 sparsity
r766 = {}
for sp in (0.0, 0.5, 0.9, 0.99, 1.0):
    As = A0.copy(); mask = rng.random(As.shape) < sp; As[mask] = 0
    e2, _ = qgemm(As, B0, F['e4m3'])
    r766[f'sp{sp}'] = {'mean_abs': float(np.abs(e2).mean()), 'max_abs': float(np.abs(e2).max())}
outd(766, r766)
# 768 saturation symmetry (scalar)
for name, fmt2 in F.items():
    xp = np.full(1000, fmt2.max_finite * 4); _, dp, _ = fmt2.quantize(xp); _, dn, _ = fmt2.quantize(-xp)
    if name == 'e4m3': r768 = {'e4m3_pos_err': float(np.abs(dp[0] - xp[0])), 'e4m3_neg_err': float(np.abs(dn[0] + xp[0]))}
    else: r768.update({'e5m2_pos_kind_inf': bool(np.isinf(dp[0])), 'e5m2_neg_kind_inf': bool(np.isinf(dn[0]))})
out(768, **r768)
# 769 lattice spacing per exponent bin (scalar ramp)
fmt = F['e4m3']; gaps = {}
for e_ in (-4, -1, 2, 5):
    lo_, hi_ = 2.0 ** e_, 2.0 ** (e_ + 1)
    x = np.linspace(lo_, hi_, 200_001); _, deq, _ = fmt.quantize(x)
    u = np.unique(deq); gaps[f'bin{e_}'] = {'measured_gap': float(np.median(np.diff(u))), 'theory_gap': float(2.0 ** (e_ - 3))}
out(769, **gaps)
# 770 bias vs scale magnitude; 771/831 offset effects
r770 = {}
for s in (0.01, 0.1, 1.0, 10.0, 100.0):
    e2, _ = qgemm(A0 * s, B0, F['e4m3'])
    r770[f's{s}'] = float(e2.mean() / (np.abs(e2).mean() + 1e-300))
out(770, bias_over_meanabs_by_scale=r770)
r771 = {}
for off in (0.0, 0.5, 1.0, 2.0, 4.0):
    e2, r2 = qgemm(A0 + off, B0, F['e4m3'])
    r771[f'off{off}'] = {'bias': float(e2.mean()), 'mean_abs': float(np.abs(e2).mean())}
outd(771, r771); out(831, offset0_meanabs=r771['off0.0']['mean_abs'], offset4_meanabs=r771['off4.0']['mean_abs'])
# 772 cross-format error correlation
out(772, corr_e4m3_e5m2=float(np.corrcoef(E['e4m3'].ravel(), E['e5m2'].ravel())[0, 1]))
# 773 averaging passes: deterministic vs stochastic-rounding emulation
def qsr(x, fmt, rng_):
    s = np.max(np.abs(x)) / fmt.max_finite if np.max(np.abs(x)) > 0 else 1.0
    xs = x / s; _, deq, _ = fmt.quantize(xs)
    lo = deq.copy()
    # stochastic: move to neighbour with prob = distance/step
    idx = np.searchsorted(fmt.vals, np.abs(xs))
    hi_v = fmt.vals[np.minimum(idx, len(fmt.vals) - 1)]; lo_v = fmt.vals[np.maximum(idx - 1, 0)]
    step = np.maximum(hi_v - lo_v, 1e-300); p_up = (np.abs(xs) - lo_v) / step
    up = rng_.random(x.shape) < p_up
    sr = np.where(up, hi_v, lo_v) * np.sign(xs)
    return sr * s
ref1 = A0 @ B0
det_err = np.abs(q(A0, F['e4m3'])[0] @ q(B0, F['e4m3'])[0] - ref1).mean()
sr_errs = {}
for n_ in (1, 4, 16):
    acc = np.zeros_like(ref1)
    for _ in range(n_):
        acc += qsr(A0, F['e4m3'], rng) @ qsr(B0, F['e4m3'], rng)
    sr_errs[f'n{n_}'] = float(np.abs(acc / n_ - ref1).mean())
out(773, deterministic_pass_meanabs=float(det_err), sr_averaged=sr_errs,
    note='deterministic passes are identical: averaging removes nothing')
# 779 input families at matched variance
r779 = {}
for fam, gen in (('gaussian', lambda: rng.standard_normal((M, K))),
                 ('uniform', lambda: rng.uniform(-np.sqrt(3), np.sqrt(3), (M, K))),
                 ('heavytail', lambda: rng.standard_t(3, (M, K)) / np.sqrt(3))):
    e2, _ = qgemm(gen() * 0.7, B0, F['e4m3'])
    ae = np.abs(e2).ravel(); r779[fam] = {'mean': float(ae.mean()), 'p99_over_mean': float(np.percentile(ae, 99) / ae.mean()),
                                          'max_over_mean': float(ae.max() / ae.mean())}
out(779, **r779)
# 780 correlated inputs
r780 = {}
for rho in (0.0, 0.5, 0.9):
    z = rng.standard_normal((M, 1)); Ac = np.sqrt(1 - rho) * rng.standard_normal((M, K)) + np.sqrt(rho) * z
    e2, _ = qgemm(Ac * 0.7, B0, F['e4m3']); ae = np.abs(e2).ravel()
    r780[f'rho{rho}'] = {'mean': float(ae.mean()), 'p99_over_mean': float(np.percentile(ae, 99) / ae.mean())}
out(780, **r780)
# 781 single outlier element
Ao = A0.copy(); Ao[3, 100] = 300.0
e2, r2 = qgemm(Ao, B0, F['e4m3'])
row_e = np.abs(e2).mean(axis=1)
out(781, outlier_row_mean_abs=float(row_e[3]), other_rows_mean=float(np.delete(row_e, 3).mean()),
    outlier_row_ref_rms=float(np.sqrt((r2[3] ** 2).mean())), note='damage confined to the outlier row, spread across its channels')
# 782 channel profile; 783 channel vs position under permutation
prof = np.abs(E['e4m3']).mean(axis=0)
out(782, first8=[float(v) for v in prof[:8]], last8=[float(v) for v in prof[-8:]],
    edge_vs_middle=float((prof[:16].mean() + prof[-16:].mean()) / 2 / prof[112:144].mean()))
perm = rng.permutation(N)
e2, _ = qgemm(A0, B0[:, perm], F['e4m3'])
prof2 = np.abs(e2).mean(axis=0)
inv = np.empty(N, dtype=int); inv[perm] = np.arange(N)
out(783, corr_profile_permuted_back=float(np.corrcoef(prof, prof2[inv])[0, 1]),
    corr_profile_position=float(np.corrcoef(prof, prof2)[0, 1]),
    note='high corr when permuted back => error follows the channel (weights), not the position')
# 791 burstiness: runs of above-p99 errors along flattened index
ae = np.abs(E['e4m3']).ravel(); thr = np.percentile(ae, 99); hot = ae > thr
runs = []; cur = 0
for h in hot:
    if h: cur += 1
    elif cur: runs.append(cur); cur = 0
if cur: runs.append(cur)
runs = np.array(runs)
out(791, n_clusters=int(len(runs)), mean_cluster=float(runs.mean()), max_cluster=int(runs.max()),
    expected_mean_cluster_if_independent=float(1 / (1 - 0.01)))
# 792 error vs channel weight magnitude; 793 vs token activation magnitude
wnorm = np.sqrt((B0 ** 2).sum(axis=0))
out(792, corr_err_channel_vs_weight_norm=float(np.corrcoef(prof, wnorm)[0, 1]))
anorm = np.sqrt((A0 ** 2).sum(axis=1)); rprof = np.abs(E['e4m3']).mean(axis=1)
out(793, corr_err_row_vs_act_norm=float(np.corrcoef(rprof, anorm)[0, 1]),
    r2=float(np.corrcoef(rprof, anorm)[0, 1] ** 2))
# 794 interaction: both large vs one large (scalar products)
def cast_err(x, fmt): 
    _, d, _ = fmt.quantize(x); return np.abs(d - x)
nn_ = 150_000
L1 = np.abs(rng.standard_normal(nn_)) * 2 + 2; L2 = np.abs(rng.standard_normal(nn_)) * 2 + 2
S1 = np.abs(rng.standard_normal(nn_)) * 0.3; S2 = np.abs(rng.standard_normal(nn_)) * 0.3
out(794, note='relative cast error of the product value, by factor regime',
    relerr_both_large=float((cast_err(L1 * L2, F['e4m3']) / (L1 * L2)).mean()),
    relerr_one_large=float((cast_err(L1 * S1, F['e4m3']) / (L1 * S1)).mean()),
    relerr_both_small=float((cast_err(S1 * S2, F['e4m3']) / (S1 * S2)).mean()),
    abserr_both_large=float(cast_err(L1 * L2, F['e4m3']).mean()),
    abserr_one_large=float(cast_err(L1 * S1, F['e4m3']).mean()))
# 795 sign flips binned by |ref|; 796 near-zero relative error
sgn = (np.sign(E['e4m3'] + R) != np.sign(R)) & (R != 0)
qb = np.quantile(np.abs(R), np.linspace(0, 1, 9)); fr = []
for i in range(8):
    m = (np.abs(R) >= qb[i]) & (np.abs(R) <= qb[i + 1]); fr.append(float(sgn[m].mean()))
out(795, signflip_rate_by_mag_octile=fr)
nz = np.abs(R) < np.quantile(np.abs(R), 0.05)
out(796, nearzero_rel_err_median=float(np.median(np.abs(E['e4m3'][nz]) / (np.abs(R)[nz] + 1e-300))),
    nearzero_rel_err_p90=float(np.percentile(np.abs(E['e4m3'][nz]) / (np.abs(R)[nz] + 1e-300), 90)))
# 797 cancellation
r797 = {}
for cr in (0.0, 0.9, 0.99, 0.999):
    # build A row pairs whose dot with a B column nearly cancels: use A and -A*(1-eps) halves
    Ah = rng.standard_normal((128, K // 2)); Ac = np.concatenate([Ah, -Ah * (1 - (1 - cr))], axis=1) if cr > 0 else rng.standard_normal((128, K))
    Bc = rng.standard_normal((K, 64))
    e2, r2 = qgemm(Ac, Bc, F['e4m3'])
    gross = np.abs(Ac) @ np.abs(Bc)
    ratio = np.abs(r2) / (gross + 1e-300)
    m = ratio < 0.05
    r797[f'cr{cr}'] = {'mean_rel_err_near_cancel': float((np.abs(e2)[m] / (np.abs(r2)[m] + 1e-300)).mean()) if m.any() else None,
                       'mean_abs_err': float(np.abs(e2).mean())}
outd(797, r797)
# 798 reduction-length growth
r798 = {}
for K_ in (64, 256, 1024, 4096):
    A_ = rng.standard_normal((128, K_)) * 0.7; B_ = rng.standard_normal((K_, 128)) * (0.4 * np.sqrt(512 / K_))
    e2, r2 = qgemm(A_, B_, F['e4m3'])
    r798[f'K{K_}'] = {'rms_err': float(np.sqrt((e2 ** 2).mean())), 'rel_rms': float(np.sqrt((e2 ** 2).mean()) / np.sqrt((r2 ** 2).mean()))}
ks = np.array([64, 256, 1024, 4096]); rmsv = np.array([r798[f'K{int(k)}']['rms_err'] for k in ks])
outd(798, dict(r798, abs_rms_growth_exponent=float(np.polyfit(np.log(ks), np.log(rmsv), 1)[0]),
    note='0.5 = random-walk (independent), 1.0 = systematic; B rescaled to hold output scale ~constant'))
# 799 normalisation
An = A0 / np.sqrt((A0 ** 2).mean(axis=1, keepdims=True)) * np.sqrt(K) * 0.7 / np.sqrt(K) * np.sqrt(K)
An = A0 / np.sqrt((A0 ** 2).mean(axis=1, keepdims=True)) * 0.7
e2, r2 = qgemm(An, B0, F['e4m3']); e3, r3 = qgemm(A0, B0, F['e4m3'])
out(799, raw_meanabs=float(np.abs(e3).mean()), norm_meanabs=float(np.abs(e2).mean()),
    raw_rel=float(np.abs(e3).mean() / np.abs(r3).mean()), norm_rel=float(np.abs(e2).mean() / np.abs(r2).mean()))
# 802 bias per exponent bin of output
r802 = {}
for e_ in (-6, -3, 0, 3):
    m = (np.abs(R) >= 2.0 ** e_) & (np.abs(R) < 2.0 ** (e_ + 1))
    if m.sum() > 50: r802[f'bin{e_}'] = {'bias': float(E['e4m3'][m].mean()), 'mean_abs': float(np.abs(E['e4m3'][m]).mean()), 'n': int(m.sum())}
outd(802, r802)
# 803 mantissa patterns
xp = (rng.integers(1, 64, 400_000) / 16.0)  # trailing-zero mantissas in binary (multiples of 1/16)
xr = rng.uniform(0.0625, 4.0, 400_000)
ep_ = cast_err(xp, F['e4m3']); er_ = cast_err(xr, F['e4m3'])
out(803, pattern_mean_err=float(ep_.mean()), random_mean_err=float(er_.mean()),
    pattern_share_exact=float(np.mean(ep_ == 0)))
# 816 parallel/perpendicular split
num = (E['e4m3'] * R).sum(axis=1); den = (R ** 2).sum(axis=1)
par = num / np.sqrt(den); perp2 = (E['e4m3'] ** 2).sum(axis=1) - par ** 2
out(816, parallel_energy_share=float((par ** 2).sum() / (E['e4m3'] ** 2).sum()),
    note='~1/N share expected if error were aligned with the signal; isotropic error gives parallel share = 1/N of energy per row on average')
# 817/818/819/820/821 spectral structure of the error matrix
Em = E['e4m3']
sv = np.linalg.svd(Em, compute_uv=False); ev = sv ** 2
out(819, spectral_over_frobenius=float(sv[0] / np.sqrt(ev.sum())))
out(820, rank_90pct_energy=int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1), N=N)
_, svB, _ = np.linalg.svd(B0, full_matrices=False)
U, _, _ = np.linalg.svd(Em, full_matrices=True)
# error energy along B's right-singular directions (columns of V of B)
_, _, VtB = np.linalg.svd(B0, full_matrices=False)
proj = (Em @ VtB.T) ** 2  # energy per direction summed over rows... per-direction totals:
per_dir = proj.sum(axis=0); per_dir = per_dir / per_dir.sum()
out(817, top_dir_energy_share=float(per_dir[0]), flat_baseline=float(1 / N), top8_share=float(per_dir[:8].sum()))
out(818, in_top32_subspace_share=float(per_dir[:32].sum()))
C = np.cov(Em.T); evC = np.linalg.eigvalsh(C)[::-1]
out(821, cov_top_eig_share=float(evC[0] / evC.sum()), cov_eff_rank=float((evC.sum() ** 2) / (evC ** 2).sum()), N=N)
# 822 channel-normalised tail
st = E['e4m3'] / (np.abs(E['e4m3']).std(axis=0) + 1e-300)
chan_max = np.abs(st).max(axis=0)
out(822, top1pct_channels_share_of_global_max_events=float(np.sort(chan_max)[-N // 100:].sum() / chan_max.sum()),
    global_p999=float(np.percentile(np.abs(st), 99.9)))
# 827 within-block profile; 828 small elements vs block max
xb = rng.standard_normal((200_000, 32)) * np.exp(rng.standard_normal((200_000, 1)) * 1.5)
_, deq, _ = F['e4m3'].quantize(xb / (np.abs(xb).max(axis=1, keepdims=True) / F['e4m3'].max_finite))
err_b = np.abs(deq * (np.abs(xb).max(axis=1, keepdims=True) / F['e4m3'].max_finite) - xb)
out(827, profile_first=float(err_b[:, 0].mean()), profile_mid=float(err_b[:, 16].mean()), profile_last=float(err_b[:, 31].mean()),
    profile_ratio_last_first=float(err_b[:, 31].mean() / err_b[:, 0].mean()))
ratio = np.abs(xb) / (np.abs(xb).max(axis=1, keepdims=True) + 1e-300)
rel_b = err_b / (np.abs(xb) + 1e-300)
out(828, rel_err_smallest_decile=float(rel_b[ratio < 0.1].mean()), rel_err_largest_decile=float(rel_b[ratio > 0.9].mean()),
    abs_err_smallest_decile=float(err_b[ratio < 0.1].mean()))
# 829 pooled vs per-scale mixture
scales = np.repeat([0.01, 1.0, 100.0], 100_000)
xs2 = rng.standard_normal(300_000) * scales
_, deq, _ = F['e4m3'].quantize(xs2 / scales * 0 + xs2 / (scales / 1.0))  # per-group scale = its own amax proxy below
# cleaner: quantise each group with its own amax scale, pool standardised errors
std_errs = []
for s in (0.01, 1.0, 100.0):
    xg = rng.standard_normal(100_000) * s
    _, dg, _ = F['e4m3'].quantize(xg / (np.abs(xg).max() / F['e4m3'].max_finite))
    std_errs.append((dg * (np.abs(xg).max() / F['e4m3'].max_finite) - xg) / s)
pooled = np.concatenate(std_errs)
out(829, pooled_kurtosis=float(_st.kurtosis(pooled)), per_group_kurtosis=float(_st.kurtosis(std_errs[0])),
    note='standardised per-scale errors are scale-invariant by construction; pooled shape = per-scale shape')
# 838 paired symmetry
xp2 = rng.standard_normal((128, K)) * 0.7
sp_ = (q(xp2, F['e4m3'])[0] @ B0); sn_ = (q(-xp2, F['e4m3'])[0] @ B0)
out(838, symmetry_break_rms=float(np.sqrt(((sp_ + sn_) ** 2).mean())), score_rms=float(np.sqrt((sp_ ** 2).mean())))
# 839 frequency components: error spectrum of a structured signal along K
sig = np.sin(2 * np.pi * 3 * np.arange(K) / K) + 0.5 * np.sin(2 * np.pi * 40 * np.arange(K) / K)
Asig = np.tile(sig, (64, 1)) * (1 + 0.1 * rng.standard_normal((64, K)))
e2, _ = qgemm(Asig, B0, F['e4m3'])
# error per input frequency: cast error of the pure tones
for f_ in (3, 40, 120):
    tone = np.sin(2 * np.pi * f_ * np.arange(K) / K)
    _, dq, _ = F['e4m3'].quantize(tone / (1.0 / F['e4m3'].max_finite) * 0 + tone * (F['e4m3'].max_finite / 1.0) / F['e4m3'].max_finite)
    if f_ == 3: r839 = {'tone3_rel': float(np.abs(dq - tone).mean())}
    elif f_ == 40: r839['tone40_rel'] = float(np.abs(dq - tone).mean())
    else: r839['tone120_rel'] = float(np.abs(dq - tone).mean())
out(839, **r839, note='relative cast error per tone frequency at matched amplitude')
# 843 mixed regions / transition zone (block-32 over a magnitude step)
xm = np.concatenate([rng.standard_normal(16) * 0.01, rng.standard_normal(16) * 10.0])[None, :].repeat(50_000, axis=0)
_, deq, _ = F['e4m3'].quantize(xm / (np.abs(xm).max(axis=1, keepdims=True) / F['e4m3'].max_finite))
errm = np.abs(deq * (np.abs(xm).max(axis=1, keepdims=True) / F['e4m3'].max_finite) - xm)
out(843, small_region_rel_err=float((errm[:, :16] / 0.01).mean()), large_region_rel_err=float((errm[:, 16:] / 10.0).mean()),
    note='one shared block scale: small region inherits the large region step size')
# 845/846 distances and angles
X1 = q(A0, F['e4m3'])[0] @ q(B0, F['e4m3'])[0]
i1, i2 = rng.integers(0, M, 400), rng.integers(0, M, 400)
d_ref = np.sqrt(((R[i1] - R[i2]) ** 2).sum(axis=1)); d_q = np.sqrt(((X1[i1] - X1[i2]) ** 2).sum(axis=1))
cos_ref = (R[i1] * R[i2]).sum(axis=1) / (np.sqrt((R[i1] ** 2).sum(axis=1)) * np.sqrt((R[i2] ** 2).sum(axis=1)) + 1e-300)
cos_q = (X1[i1] * X1[i2]).sum(axis=1) / (np.sqrt((X1[i1] ** 2).sum(axis=1)) * np.sqrt((X1[i2] ** 2).sum(axis=1)) + 1e-300)
out(845, distance_rel_distortion_mean=float(np.mean(np.abs(d_q - d_ref) / (d_ref + 1e-300))),
    predicted_from_element_err=float(np.sqrt(2) * np.abs(E['e4m3']).mean() / (np.abs(R).mean() + 1e-300)))
out(846, angular_distortion_mean_rad=float(np.mean(np.abs(np.arccos(np.clip(cos_q, -1, 1)) - np.arccos(np.clip(cos_ref, -1, 1))))))
print('err_stats1 COMPLETE', flush=True)

