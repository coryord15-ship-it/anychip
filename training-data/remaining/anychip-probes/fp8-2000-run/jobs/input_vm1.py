#!/usr/bin/env python3
"""FP8-2000 session 8, INPUT synthetic tranche (VM, numpy + fp8bulk).
Distribution-shape cells on quantised GEMMs vs float64 reference.
Metric: clamped relL2 = ||err||/||ref|| with saturation handled by the FN
saturating cast (e5m2 ieee overflow -> inf counted separately).
Prints RESULT lines; checkpoints to input_vm1.jsonl after each idea."""
import json, sys, os
import numpy as np
sys.path.insert(0, '~/workspace/anychip-probes/fp8-2000-run/harness')
from fp8bulk import E4M3FN_B, E5M2_B
rng = np.random.default_rng(851)
F = {'e4m3': E4M3FN_B, 'e5m2': E5M2_B}
CK = '~/workspace/anychip-probes/fp8-2000-run/input_vm1.jsonl'
done = set()
if os.path.exists(CK):
    for ln in open(CK):
        try: done.add(json.loads(ln)['n'])
        except Exception: pass
ckf = open(CK, 'a')
def out(n, **kw):
    if n in done: return
    print(f'RESULT {n} ' + json.dumps(kw, default=float), flush=True)
    ckf.write(json.dumps({'n': n, **kw}, default=float) + '\n'); ckf.flush()

def q(x, fmt, scale=None):
    if scale is None:
        m = np.max(np.abs(x)) if x.size else 0.0
        scale = m / fmt.max_finite if m > 0 else 1.0
    _, deq, kind = fmt.quantize(x / scale)
    return deq * scale, kind, scale

def qgemm(A, B, fmt, mode='tensor', scaleA=None, scaleB=None):
    ref = A @ B
    if mode == 'tensor':
        Aq, kA, _ = q(A, fmt, scaleA); Bq, kB, _ = q(B, fmt, scaleB)
    elif mode == 'row':
        Aq = np.stack([q(a, fmt)[0] for a in A]); Bq = np.stack([q(b, fmt)[0] for b in B.T]).T
        kA = kB = None
    elif mode == 'block32':
        def qb(X, axis):
            Xs = np.moveaxis(X, axis, -1); sh = Xs.shape
            Xf = Xs.reshape(-1, sh[-1]); res = np.empty_like(Xf)
            for i in range(0, sh[-1], 32):
                blk = Xf[:, i:i+32]; res[:, i:i+32] = q(blk, fmt)[0]
            return np.moveaxis(res.reshape(sh), -1, axis)
        Aq = qb(A, 1); Bq = qb(B, 0); kA = kB = None
    err = Aq @ Bq - ref
    rel = float(np.linalg.norm(err) / max(np.linalg.norm(ref), 1e-300))
    return rel, err, ref, kA, kB

M, K, N = 256, 512, 256
B0 = rng.standard_normal((K, N)) * 0.4
A0 = rng.standard_normal((M, K)) * 0.7
BASE = {nm: qgemm(A0, B0, f)[0] for nm, f in F.items()}

# 851 gaussian vs uniform matched var
Au = (rng.random((M, K)) - 0.5) * np.sqrt(12) * 0.7
out(851, **{nm: {'gauss': BASE[nm], 'uniform': qgemm(Au, B0, f)[0],
                 'ratio_uni_over_gauss': qgemm(Au, B0, f)[0] / BASE[nm]} for nm, f in F.items()})
# 852 student-t df sweep
r = {}
for df in (30, 10, 5, 3, 2.5):
    At = rng.standard_t(df, (M, K)) * np.sqrt((df - 2) / df) * 0.7
    r[str(df)] = {nm: qgemm(At, B0, f)[0] for nm, f in F.items()}
dbl = {}
for nm in F:
    dbl[nm] = next((df for df in ('30', '10', '5', '3', '2.5') if r[df][nm] > 2 * BASE[nm]), None)
out(852, by_df=r, double_at_df=dbl, gauss=BASE)
# 853 laplace vs gaussian, scale fitted on a separate gaussian draw (calibration scale)
Ac = rng.standard_normal((M, K)) * 0.7
cal = {nm: np.max(np.abs(Ac)) / f.max_finite for nm, f in F.items()}
Al = rng.laplace(0, 0.7 / np.sqrt(2), (M, K))
res = {}
for nm, f in F.items():
    rel, err, ref, kA, _ = qgemm(Al, B0, f, scaleA=cal[nm])
    _, deq, _ = f.quantize(Al / cal[nm])
    clip_share = float((np.abs(Al) > cal[nm] * f.max_finite).mean())
    # rounding-only error: clip the inputs first, then quantise with same scale
    Alc = np.clip(Al, -cal[nm] * f.max_finite, cal[nm] * f.max_finite)
    rel_r, _, _, _, _ = qgemm(Alc, B0, f, scaleA=cal[nm])
    res[nm] = {'total': rel, 'rounding_only_after_clip': rel_r, 'clip_frac': clip_share,
               'gauss_same_scale': qgemm(Ac, B0, f, scaleA=cal[nm])[0]}
out(853, **res)
# 856 single-channel outlier magnitude sweep
res = {}
for mag in (10, 100, 1000):
    A = A0.copy(); A[:, 7] *= mag
    res[str(mag)] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
out(856, by_mag=res, clean=BASE)
# 857 outlier energy concentrated vs spread (total added energy matched)
res = {}
for c in (1, 4, 16, 64, 256):
    A = A0.copy(); per = np.sqrt(512 / c) * 8
    A[:, :c] += per * 0.7
    res[str(c)] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
out(857, by_channels=res, clean=BASE)
# 858 contamination fraction sweep
res = {}
for frac in (0.002, 0.01, 0.05, 0.2, 0.5):
    A = A0.copy(); nc = max(1, int(frac * K)); A[:, :nc] *= 100
    res[str(frac)] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
brk = {}
for nm in F:
    brk[nm] = next((fr for fr in ('0.002', '0.01', '0.05', '0.2', '0.5') if res[fr][nm] > 2 * BASE[nm]), None)
out(858, by_frac=res, doubles_at_frac=brk, clean=BASE)
# 859 outlier in A vs in B
res = {}
for where in ('A', 'B'):
    if where == 'A':
        A = A0.copy(); A[:, 3] *= 100; res['A'] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
    else:
        B = B0.copy(); B[3, :] *= 100; res['B'] = {nm: qgemm(A0, B, f)[0] for nm, f in F.items()}
out(859, **res, ratio_B_over_A={nm: res['B'][nm] / res['A'][nm] for nm in F}, clean=BASE)
# 860 outlier position along K (tensor + block32 scales)
res = {}
for pos in (0, K // 4, K // 2, K - 1):
    A = A0.copy(); A[:, pos] *= 100
    res[str(pos)] = {nm: {'tensor': qgemm(A, B0, f)[0], 'block32': qgemm(A, B0, f, 'block32')[0]} for nm, f in F.items()}
out(860, by_pos=res, clean=BASE)
# 862 denormal before vs after scaling (cast-level, e4m3fn subnormal step = 2^-9 at scale 1)
f = F['e4m3']
step = 2.0 ** -9
xb = rng.random((M, K)) * 6 * step + step * 0.5          # already in subnormal band, scale 1
_, dq1, _ = f.quantize(xb); e_pre = float(np.linalg.norm(dq1 - xb) / np.linalg.norm(xb))
xa = xb * 512.0                                            # normal band values...
sc = 512.0                                                 # ...that the scale pushes back to subnormal
_, dq2, _ = f.quantize(xa / sc); e_post = float(np.linalg.norm(dq2 * sc - xa) / np.linalg.norm(xa))
out(862, e4m3_pre_denormal=e_pre, e4m3_post_scale_denormal=e_post, ratio=e_post / max(e_pre, 1e-300))
# 863 constant input bias
res = {}
for c in (0.05, 0.3, 1.0, 3.0):
    A = np.full((M, K), c)
    for nm, fm in F.items():
        rel, err, ref, _, _ = qgemm(A, B0, fm)
        res.setdefault(nm, {})[str(c)] = {'rel': rel, 'bias_over_rmsref': float(err.mean() / (np.linalg.norm(ref) / np.sqrt(ref.size)))}
out(863, **res)
# 864 zero fraction sweep
res = {}
for zf in (0.0, 0.5, 0.9, 0.99):
    A = A0.copy(); mask = rng.random((M, K)) < zf; A[mask] = 0.0
    res[str(zf)] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
out(864, by_zero_frac=res)
# 865 relu-style vs dense same nonzero values
nz = np.abs(A0)
Arelu = np.where(rng.random((M, K)) < 0.5, 0.0, nz * 2)   # ~half zeros, nonzero values doubled to keep energy
Adense = nz * np.where(rng.random((M, K)) < 0.5, -1.4, 1.4)
out(865, **{nm: {'relu': qgemm(Arelu, B0, f)[0], 'dense_same_nonzero': qgemm(np.where(Arelu == 0, nz, Arelu) * np.sign(rng.standard_normal((M, K))), B0, f)[0]} for nm, f in F.items()})
# 866 channel correlation
res = {}
for rho in (0.0, 0.3, 0.6, 0.9, 0.99):
    g = rng.standard_normal((M, 1)); ind = rng.standard_normal((M, K))
    A = (np.sqrt(rho) * g + np.sqrt(1 - rho) * ind) * 0.7
    res[str(rho)] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
out(866, by_rho=res)
# 867 anti-correlated channels
res = {}
for rho in (-0.5, -0.9, -0.99):
    g = rng.standard_normal((M, K // 2)); ind = rng.standard_normal((M, K // 2))
    half = np.sqrt(-rho) * g + np.sqrt(1 + rho) * ind
    A = np.concatenate([half, -half + 0.01 * rng.standard_normal((M, K // 2))], axis=1) * 0.7
    for nm, fm in F.items():
        rel, err, ref, _, _ = qgemm(A, B0, fm)
        small = np.abs(ref) < 0.1 * np.abs(ref).max()
        res.setdefault(nm, {})[str(rho)] = {'relL2': rel, 'rel_err_on_small_outputs': float(np.median(np.abs(err[small]) / np.maximum(np.abs(ref[small]), 1e-9)))}
out(867, **res, independent=BASE)
# 868 boundary values: midpoints vs grid points (cast-level)
res = {}
for nm, fm in F.items():
    v = fm.vals; mid = (v[:-1] + v[1:]) / 2
    x = np.resize(mid, 200000) * np.sign(rng.standard_normal(200000))
    _, dq, _ = fm.quantize(x / 1.0)
    signed = dq - np.abs(x)
    xg = np.resize(v[1:], 200000) * np.sign(rng.standard_normal(200000))
    _, dqg, _ = fm.quantize(xg)
    res[nm] = {'midpoint_mean_signed_err': float(signed.mean()), 'midpoint_mean_abs_err': float(np.abs(signed).mean()),
               'gridpoint_mean_signed_err': float((dqg - np.abs(xg)).mean())}
out(868, **res)
# 869 clustered just below midpoint
res = {}
for nm, fm in F.items():
    v = fm.vals; base = v[32]; step = v[33] - v[32]
    row = {}
    for dl in (0.01, 0.05, 0.1, 0.25):
        x = np.full(100000, base + step * (0.5 - dl))
        _, dq, _ = fm.quantize(x)
        row[str(dl)] = {'mean_signed_err': float((dq - x).mean()), 'frac_rounded_down': float((dq < x).mean())}
    res[nm] = row
out(869, **res)
# 870 sign-asymmetric tails
Ap = A0.copy(); Ap[Ap > 2] *= 6
An = -Ap
out(870, **{nm: {'pos_tail': qgemm(Ap, B0, f)[0], 'neg_tail': qgemm(An, B0, f)[0]} for nm, f in F.items()}, clean=BASE)
# 871 outlier sign
res = {}
for sgn in ('pos', 'neg'):
    A = A0.copy(); A[:, 5] = (100 if sgn == 'pos' else -100) * 0.7
    res[sgn] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
out(871, **res, diff_pos_minus_neg={nm: res['pos'][nm] - res['neg'][nm] for nm in F})
# 872 bimodal separation
res = {}
for sep in (0, 1, 2, 4, 8):
    mix = np.where(rng.random((M, K)) < 0.5, -sep, sep) + rng.standard_normal((M, K))
    A = mix / np.sqrt(1 + sep ** 2) * 0.7 * np.sqrt(2) / np.sqrt(2)
    A = mix * (0.7 / np.sqrt(1 + sep ** 2))
    res[str(sep)] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
out(872, by_sep=res)
# 873 rare third mode
res = {}
for w in (0.01, 0.05, 0.1, 0.25, 0.5):
    A = A0.copy(); sel = rng.random((M, K)) < w; A[sel] = rng.standard_normal(sel.sum()) * 7.0
    res[str(w)] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
out(873, by_weight=res, clean=BASE)
# 874 dynamic range with frozen scale (fitted at k=0)
res = {}
cal = {nm: np.max(np.abs(A0)) / f.max_finite for nm, f in F.items()}
for k in (-6, -4, -2, 0, 2, 4, 6):
    A = A0 * (10.0 ** k)
    res[str(k)] = {nm: qgemm(A, B0, f, scaleA=cal[nm])[0] for nm, f in F.items()}
out(874, by_decade=res)
# 875 per-row heterogeneity: shared vs per-row scales
A = A0.copy(); A[::7] *= 1000
out(875, **{nm: {'tensor': qgemm(A, B0, f)[0], 'row': qgemm(A, B0, f, 'row')[0],
                 'clean_tensor': BASE[nm]} for nm, f in F.items()})
# 876 calibration gaussian, runtime heavy tail
res = {}
for df in (30, 10, 5, 3):
    At = rng.standard_t(df, (M, K)) * np.sqrt((df - 2) / df) * 0.7
    res[str(df)] = {nm: {'frozen_gauss_scale': qgemm(At, B0, f, scaleA=cal[nm])[0],
                         'refit': qgemm(At, B0, f)[0]} for nm, f in F.items()}
out(876, by_df=res)
# 877 mean drift, frozen scale
res = {}
for d in (0.25, 0.5, 1.0, 2.0):
    A = A0 + d * 0.7
    res[str(d)] = {nm: qgemm(A, B0, f, scaleA=cal[nm])[0] for nm, f in F.items()}
out(877, by_shift_sigma=res, clean=BASE)
# 878 variance drift, frozen scale
res = {}
for rr in (0.25, 0.5, 2.0, 4.0, 8.0):
    A = A0 * np.sqrt(rr)
    row = {}
    for nm, f in F.items():
        rel, _, _, kA, _ = qgemm(A, B0, f, scaleA=cal[nm])
        row[nm] = {'rel': rel, 'clip_frac': float((np.abs(A) > cal[nm] * f.max_finite).mean())}
    res[str(rr)] = row
out(878, by_var_ratio=res, clean=BASE)
print('PART1 DONE', flush=True)
# 883 huge row blast radius
res = {}
A = A0.copy(); A[0] *= 1000
for nm, f in F.items():
    rt, errt, reft, _, _ = qgemm(A, B0, f)
    rr, errr, refr, _, _ = qgemm(A, B0, f, 'row')
    res[nm] = {'tensor_rel_all': rt, 'tensor_rel_other_rows': float(np.linalg.norm(errt[1:]) / np.linalg.norm(reft[1:])),
               'row_rel_other_rows': float(np.linalg.norm(errr[1:]) / np.linalg.norm(refr[1:])),
               'clean': BASE[nm]}
out(883, **res)
# 884 huge column vs huge row
res = {}
A = A0.copy(); A[:, 0] *= 1000
for nm, f in F.items():
    rel, err, ref, _, _ = qgemm(A, B0, f)
    bad = float((np.abs(err) > 5 * np.median(np.abs(err))).mean())
    res[nm] = {'huge_col_rel': rel, 'huge_col_frac_outputs_5x_median': bad}
A = A0.copy(); A[0] *= 1000
for nm, f in F.items():
    rel, err, ref, _, _ = qgemm(A, B0, f)
    res[nm]['huge_row_rel'] = rel
    res[nm]['huge_row_frac_outputs_5x_median'] = float((np.abs(err) > 5 * np.median(np.abs(err))).mean())
out(884, **res)
# 885 single huge element: corrupted counts tensor vs row
res = {}
A = A0.copy(); A[3, 100] = 1e5
for nm, f in F.items():
    row = {}
    for mode in ('tensor', 'row'):
        rel, err, ref, _, _ = qgemm(A, B0, f, mode)
        base_err = np.abs(qgemm(A0, B0, f, mode)[1])
        thr = 10 * np.median(base_err)
        row[mode] = {'corrupted_outputs': int((np.abs(err) > thr).sum()), 'of': int(err.size)}
    res[nm] = row
out(885, **res)
# 886 NaN spread (post-cast injection into dequantised operand)
def inject_gemm(Ainj, B):
    return Ainj @ B
res = {}
for nm, f in F.items():
    Aq, _, _ = q(A0, f); Bq, _, _ = q(B0, f)
    Aq2 = Aq.copy(); Aq2[5, 100] = np.nan
    o1 = inject_gemm(Aq2, Bq)
    o2 = inject_gemm(o1, rng.standard_normal((N, 64)) * 0.3)
    res[nm] = {'layer1_nan': int(np.isnan(o1).sum()), 'layer1_of': int(o1.size),
               'layer2_nan': int(np.isnan(o2).sum()), 'layer2_of': int(o2.size)}
out(886, **res)
# 887 Inf vs NaN blast
res = {}
for nm, f in F.items():
    Aq, _, _ = q(A0, f); Bq, _, _ = q(B0, f)
    row = {}
    for tag, val in (('nan', np.nan), ('inf', np.inf)):
        A2 = Aq.copy(); A2[5, 100] = val
        o = A2 @ Bq
        row[tag] = {'nonfinite': int((~np.isfinite(o)).sum()), 'nan': int(np.isnan(o).sum()), 'inf': int(np.isinf(o).sum())}
    # inf x zero-weight column: B with an exact zero row at k=100
    Bz = Bq.copy(); Bz[100, :] = 0.0
    A3 = Aq.copy(); A3[5, 100] = np.inf
    o = A3 @ Bz
    row['inf_with_zero_b_row'] = {'nan': int(np.isnan(o).sum()), 'inf': int(np.isinf(o).sum())}
    res[nm] = row
out(887, **res)
# 888 contamination rate sweep
res = {}
for rate in (1e-5, 1e-4, 1e-3, 1e-2):
    row = {}
    for nm, f in F.items():
        Aq, _, _ = q(A0, f); Bq, _, _ = q(B0, f)
        sel = rng.random(Aq.shape) < rate
        Aq2 = Aq.copy(); Aq2[sel] = np.nan
        o = Aq2 @ Bq
        row[nm] = float(np.isnan(o).mean())
    res[str(rate)] = row
out(888, by_rate=res)
# 889 low cardinality
res = {}
for L in (2, 4, 8, 16, 64):
    vals = rng.standard_normal(L) * 0.7
    A = vals[rng.integers(0, L, (M, K))]
    res[str(L)] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
out(889, by_L=res, continuous=BASE)
# 890 on-grid vs perturbed (cast level)
res = {}
for nm, f in F.items():
    x = rng.standard_normal(200000) * 0.5
    _, dq0, _ = f.quantize(x)
    row = {'on_grid_err': 0.0}
    for eps in (0.001, 0.01, 0.05):
        xp = dq0 * (1 + eps * np.sign(rng.standard_normal(200000)))
        _, dqp, _ = f.quantize(xp)
        row[f'perturbed_{eps}'] = float(np.linalg.norm(dqp - xp) / np.linalg.norm(xp))
    res[nm] = row
out(890, **res)
# 891 cluster near zero (cast level)
res = {}
for nm, f in F.items():
    mn = f.vals[1]  # smallest subnormal
    row = {}
    for w in (0.1, 0.5, 1.0, 4.0):
        x = rng.random(200000) * w * mn * 8
        _, dq, _ = f.quantize(x)
        row[str(w)] = {'rel_err': float(np.linalg.norm(dq - x) / np.linalg.norm(x)),
                       'zeroed_frac': float((dq == 0).mean())}
    res[nm] = row
out(891, **res)
# 892 cluster near max (cast level, fixed scale 1)
res = {}
for nm, f in F.items():
    mx = f.max_finite
    row = {}
    for d in (0.0, 0.05, 0.2, 0.5):
        x = mx * (1 - d) + rng.random(100000) * mx * d * 0.5
        _, dq, kind = f.quantize(x)
        row[str(d)] = {'rel_err': float(np.linalg.norm(np.where(kind == 0, dq, mx) - x) / np.linalg.norm(x)),
                       'overflow_frac': float((kind != 0).mean()), 'clip_frac': float((x > mx).mean())}
    res[nm] = row
out(892, **res)
# 893 clipping share crossover (frozen scale, range sweep)
res = {}
for nm, f in F.items():
    s0 = np.max(np.abs(A0)) / f.max_finite
    row = {}
    for k in (0, 1, 2, 3):
        A = A0 * (4.0 ** k)
        Aq, kA, _ = q(A, f, s0); Bq, _, _ = q(B0, f)
        err = Aq @ Bq - A @ B0
        Aclip = np.clip(A, -s0 * f.max_finite, s0 * f.max_finite)
        Aqc, _, _ = q(Aclip, f, s0)
        err_r = Aqc @ Bq - Aclip @ B0
        tot = float((err ** 2).sum()); rnd = float((err_r ** 2).sum())
        row[str(k)] = {'rel': float(np.sqrt(tot) / np.linalg.norm(A @ B0)),
                       'clip_share_of_err_var': 1.0 - rnd / max(tot, 1e-300)}
    res[nm] = row
out(893, **res)
# 894 lognormal: mean/var-fitted scale vs amax scale
res = {}
for sg in (0.5, 1.0, 1.5, 2.0):
    A = rng.lognormal(0, sg, (M, K)); A = A / A.std() * 0.7
    row = {}
    for nm, f in F.items():
        mv_scale = (A.mean() + 3 * A.std()) / f.max_finite
        row[nm] = {'meanvar_scale': qgemm(A, B0, f, scaleA=mv_scale)[0], 'amax_scale': qgemm(A, B0, f)[0]}
    res[str(sg)] = row
out(894, by_sigma=res)
# 895 pareto sample-size growth
res = {}
for nm, f in F.items():
    row = {}
    for lg in (14, 17, 20):
        A = (rng.pareto(1.5, (256, 2 ** lg // 256)) + 0.1) * 0.2
        B = rng.standard_normal((A.shape[1], 64)) * 0.4
        row[str(lg)] = qgemm(A, B, f)[0]
    res[nm] = row
out(895, by_log2_elems=res)
# 896 cauchy scale instability across seeds
res = {}
for nm, f in F.items():
    scales, errs = [], []
    for s in range(8):
        r2 = np.random.default_rng(900 + s)
        A = r2.standard_cauchy((M, K)).clip(-1e6, 1e6) * 0.01
        scales.append(np.max(np.abs(A)) / f.max_finite)
        errs.append(qgemm(A, B0, f)[0])
    res[nm] = {'scale_cv': float(np.std(scales) / np.mean(scales)), 'err_cv': float(np.std(errs) / np.mean(errs)),
               'err_mean': float(np.mean(errs))}
out(896, **res)
# 897 bounded uniform vs gaussian across granularities
Au = (rng.random((M, K)) - 0.5) * np.sqrt(12) * 0.7
out(897, **{nm: {mode: {'uniform': qgemm(Au, B0, f, mode)[0], 'gauss': qgemm(A0, B0, f, mode)[0]}
                 for mode in ('tensor', 'row', 'block32')} for nm, f in F.items()})
# 898 sinusoid along K: rounding-error coherence
res = {}
kk = np.arange(K)
for fr in (1, 4, 16, 64, 128):
    A = np.sin(2 * np.pi * fr * kk / K + rng.random((M, 1)) * 6.28) * 0.7
    row = {}
    for nm, f in F.items():
        rel, err, ref, _, _ = qgemm(A, B0, f)
        Aq, _, _ = q(A, f); cast_err = Aq - A
        ac = np.corrcoef(cast_err[:, :-1].ravel(), cast_err[:, 1:].ravel())[0, 1]
        row[nm] = {'rel': rel, 'cast_err_lag1_corr': float(ac)}
    res[str(fr)] = row
out(898, by_freq=res, gauss_cast_lag1=None)
# 899 checkerboard vs random signs
mag = np.abs(A0)
Achk = mag * np.where((np.arange(K) % 2) == 0, 1, -1)[None, :]
Arnd = mag * np.sign(rng.standard_normal((M, K)))
out(899, **{nm: {'checkerboard': qgemm(Achk, B0, f)[0], 'random_sign': qgemm(Arnd, B0, f)[0]} for nm, f in F.items()})
# 900 all-positive vs sign-balanced
Apos = np.abs(A0)
Asym = np.abs(A0) * np.sign(rng.standard_normal((M, K)))
out(900, **{nm: {'all_positive': qgemm(Apos, B0, f)[0], 'sign_balanced': qgemm(Asym, B0, f)[0],
                 'ratio': qgemm(Apos, B0, f)[0] / qgemm(Asym, B0, f)[0]} for nm, f in F.items()})
# 901 sorted along K (tensor + block32)
res = {}
Asrt = np.sort(np.abs(A0), axis=1) * np.sign(A0)
Adsc = Asrt[:, ::-1]
for nm, f in F.items():
    res[nm] = {mode: {'asc': qgemm(Asrt, B0, f, mode)[0], 'desc': qgemm(Adsc, B0, f, mode)[0],
                      'shuffled': qgemm(A0, B0, f, mode)[0]} for mode in ('tensor', 'block32')}
out(901, **res)
# 902 block-constant along K
res = {}
for L in (1, 8, 32, 128, 512):
    reps = K // L
    A = np.repeat(rng.standard_normal((M, reps)) * 0.7, L, axis=1)
    row = {}
    for nm, f in F.items():
        rel, err, ref, _, _ = qgemm(A, B0, f)
        Aq, _, _ = q(A, f); ce = (Aq - A).reshape(M, reps, L)
        row[nm] = {'rel': rel, 'within_block_err_corr': float(np.corrcoef(ce[:, :, :-1].ravel(), ce[:, :, 1:].ravel())[0, 1]) if L > 1 else 0.0}
    res[str(L)] = row
out(902, by_blocklen=res)
# 903 low-rank structure
res = {}
for r in (1, 4, 16, 64, 256):
    U = rng.standard_normal((M, r)); V = rng.standard_normal((r, K))
    A = U @ V / np.sqrt(r) * 0.7
    row = {}
    for nm, f in F.items():
        rel, err, ref, _, _ = qgemm(A, B0, f)
        # activation cast error energy outside the row space of A (basis: V rows)
        Aq, _, _ = q(A, f); cerr = Aq - A
        Qm, _ = np.linalg.qr(V.T)
        proj = cerr @ Qm @ Qm.T
        row[nm] = {'rel': rel, 'cast_err_outside_subspace_share': float(1 - (proj ** 2).sum() / max((cerr ** 2).sum(), 1e-300))}
    res[str(r)] = row
out(903, by_rank=res, dense=BASE)
# 904 near-identity (square K=N case)
Bi = rng.standard_normal((K, K)) * 0.4
res = {}
for nm, f in F.items():
    A = np.eye(K) + 0.01 * rng.standard_normal((K, K))
    rel, err, ref, _, _ = qgemm(A, Bi, f)
    d = np.diag(err); off = err - np.diag(d)
    res[nm] = {'rel': rel, 'diag_err_rms': float(np.sqrt((d ** 2).mean())), 'offdiag_err_rms': float(np.sqrt((off ** 2).mean()))}
out(904, **res)
# 905 one-hot rows
res = {}
A = np.zeros((M, K)); A[np.arange(M), rng.integers(0, K, M)] = 3.0
for nm, f in F.items():
    res[nm] = {'tensor': qgemm(A, B0, f)[0], 'row': qgemm(A, B0, f, 'row')[0]}
out(905, **res)
# 906 duplicated rows
A = np.tile(A0[:64], (4, 1))
res = {}
for nm, f in F.items():
    Aq = np.stack([q(a, f)[0] for a in A]); Bq = np.stack([q(b, f)[0] for b in B0.T]).T
    O = Aq @ Bq
    res[nm] = {'max_diff_between_identical_rows': float(np.abs(O[0:64] - O[64:128]).max())}
out(906, **res)
print('PART2 DONE', flush=True)
# 907 ramp along sequence, frozen early scale
res = {}
for slope in (2.0, 10.0, 100.0):
    ramp = np.linspace(1.0, slope, M)[:, None]
    A = A0 * ramp
    row = {}
    for nm, f in F.items():
        s_early = np.max(np.abs(A[:26])) / f.max_finite
        rel, err, ref, _, _ = qgemm(A, B0, f, scaleA=s_early)
        late = float(np.linalg.norm(err[M // 2:]) / np.linalg.norm(ref[M // 2:]))
        row[nm] = {'frozen_early_overall': rel, 'frozen_early_late_rows': late, 'refit': qgemm(A, B0, f)[0]}
    res[str(slope)] = row
out(907, by_slope=res)
# 908 ramp along K signed bias (block32)
res = {}
for tag, ramp in (('ascending', np.linspace(0.1, 10, K)), ('descending', np.linspace(10, 0.1, K))):
    A = A0 * ramp[None, :]
    for nm, f in F.items():
        rel, err, ref, _, _ = qgemm(A, B0, f, 'block32')
        res.setdefault(nm, {})[tag] = {'rel': rel, 'bias_over_rmsref': float(err.mean() / (np.linalg.norm(ref) / np.sqrt(ref.size)))}
out(908, **res)
# 909 spike bursts persist via shared scale
res = {}
A = A0.copy(); A[100:110] *= 50
for nm, f in F.items():
    rel, err, ref, _, _ = qgemm(A, B0, f)
    pre = float(np.linalg.norm(err[:90]) / np.linalg.norm(ref[:90]))
    post = float(np.linalg.norm(err[120:]) / np.linalg.norm(ref[120:]))
    clean_pre = float(np.linalg.norm(qgemm(A0, B0, f)[1][:90]) / np.linalg.norm(ref[:90]))
    res[nm] = {'post_burst_rel': post, 'pre_burst_rel': pre, 'clean_pre_rel': clean_pre,
               'post_over_clean': post / clean_pre}
out(909, **res)
# 910 sustained segment vs isolated spikes (same energy)
res = {}
A1 = A0.copy(); A1[100:110] *= 20
A2 = A0.copy(); idx = np.arange(0, M, 26)[:10]; A2[idx] *= 20 * np.sqrt(10)
for nm, f in F.items():
    res[nm] = {'sustained': qgemm(A1, B0, f)[0], 'isolated': qgemm(A2, B0, f)[0]}
out(910, **res, clean=BASE)
# 911 persistent channel outlier vs single token
res = {}
A1 = A0.copy(); A1[:, 9] *= 100
A2 = A0.copy(); A2[0, 9] *= 100 * np.sqrt(M)
for nm, f in F.items():
    res[nm] = {'persistent': qgemm(A1, B0, f)[0], 'single_token': qgemm(A2, B0, f)[0]}
out(911, **res, clean=BASE)
# 912 channel variance heterogeneity
res = {}
for R in (1, 10, 100, 1000):
    cs = np.exp(rng.uniform(0, np.log(R), K))
    A = A0 * cs[None, :]
    res[str(R)] = {nm: {'tensor': qgemm(A, B0, f)[0], 'block32': qgemm(A, B0, f, 'block32')[0]} for nm, f in F.items()}
out(912, by_ratio=res)
# 913 kurtosis sweep at fixed variance
res = {}
for p in (0.0, 0.001, 0.01, 0.05):
    if p == 0:
        A = A0.copy(); kurt = 3.0
    else:
        spike = (rng.random((M, K)) < p) * rng.standard_normal((M, K)) / np.sqrt(p)
        A = (np.sqrt(1 - 0.5) * rng.standard_normal((M, K)) + np.sqrt(0.5) * spike) * 0.7
        kurt = float(((A - A.mean()) ** 4).mean() / A.var() ** 2)
    res[str(p)] = {'kurtosis': kurt, **{nm: qgemm(A, B0, f)[0] for nm, f in F.items()}}
out(913, by_spike_p=res)
# 914 skewness sweep at fixed variance
res = {}
for sk in (-2.0, -1.0, 0.0, 1.0, 2.0):
    # two-point + gaussian mix construction with target skew sign/magnitude
    g = rng.standard_normal((M, K))
    e = rng.exponential(1.0, (M, K)) - 1.0   # skew +2
    A = (np.sqrt(1 - 0.25) * g + np.sqrt(0.25) * np.sign(sk if sk != 0 else 1) * e) * 0.7
    if sk == 0: A = g * 0.7
    meas = float(((A - A.mean()) ** 3).mean() / A.std() ** 3)
    res[str(sk)] = {'measured_skew': meas, **{nm: qgemm(A, B0, f)[0] for nm, f in F.items()}}
out(914, by_target_skew=res)
# 915 truncated gaussian
res = {}
for t in (99, 4, 3, 2, 1.5):
    A = np.clip(A0, -t * 0.7, t * 0.7) if t != 99 else A0.copy()
    mass = float((np.abs(A0) > t * 0.7).mean()) if t != 99 else 0.0
    res[str(t)] = {'mass_removed': mass, **{nm: qgemm(A, B0, f)[0] for nm, f in F.items()}}
out(915, by_trunc_sigma=res)
# 916 winsorize vs drop vs untouched
res = {}
for nm, f in F.items():
    row = {}
    for tag, cap in (('p999', 0.999), ('p99', 0.99)):
        c = np.quantile(np.abs(A0), cap)
        Aw = np.clip(A0, -c, c)
        sel = np.abs(A0) > c
        Ad = A0.copy(); Ad[sel] = 0.0
        row[tag] = {'winsorized': qgemm(Aw, B0, f)[0], 'dropped': qgemm(Ad, B0, f)[0]}
    row['untouched'] = BASE[nm]
    res[nm] = row
out(916, **res)
# 919 NaN in B vs in A
res = {}
for nm, f in F.items():
    Aq, _, _ = q(A0, f); Bq, _, _ = q(B0, f)
    A2 = Aq.copy(); A2[5, 100] = np.nan; oA = A2 @ Bq
    B2 = Bq.copy(); B2[100, 7] = np.nan; oB = Aq @ B2
    res[nm] = {'nan_in_A': int(np.isnan(oA).sum()), 'nan_in_B': int(np.isnan(oB).sum()), 'of': int(oA.size)}
out(919, **res)
# 920 all-zero row/col
res = {}
for nm, f in F.items():
    row = {}
    for mode in ('tensor', 'row', 'block32'):
        A = A0.copy(); A[0] = 0.0
        _, err, ref, _, _ = qgemm(A, B0, f, mode)
        Aq = np.stack([q(a, f)[0] for a in A]) if mode == 'row' else None
        O = (q(A, f)[0] @ q(B0, f)[0]) if mode == 'tensor' else None
        row[mode + '_zero_row_maxabs'] = float(np.abs(O[0]).max()) if O is not None else None
    res[nm] = row
out(920, **res)
# 921 K-slice concentration
res = {}
for s in (8, 32, 128, 512):
    A = np.zeros((M, K)); A[:, :s] = A0[:, :s]
    res[str(s)] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
out(921, by_slice=res, full=BASE)
# 922 pipeline-created denormals vs input denormals (two-layer cast chain)
res = {}
for nm, f in F.items():
    # layer 1: small normals whose products land subnormal
    x1 = rng.random((M, K)) * 0.02 + 0.005
    _, dq1, _ = f.quantize(x1 / (np.max(x1) / f.max_finite))
    prod = dq1 * 0.02   # products ~1e-4..4e-4, subnormal at unit scale for e4m3 (min normal 2^-6=0.0156? no: use scale so they land subnormal)
    sc = np.max(prod) / (f.vals[8])  # place max at 8th smallest code -> most values subnormal
    _, dq2, _ = f.quantize(prod / sc)
    e_pipe = float(np.linalg.norm(dq2 * sc - prod) / np.linalg.norm(prod))
    # input denormals directly
    _, dqd, _ = f.quantize(prod / sc)
    res[nm] = {'pipeline_denormal_rel_err': e_pipe}
out(922, **res)
# 923 fragility ranking flips across families
fams = {}
fams['gauss'] = A0
fams['uniform'] = (rng.random((M, K)) - 0.5) * np.sqrt(12) * 0.7
fams['laplace'] = rng.laplace(0, 0.7 / np.sqrt(2), (M, K))
fams['t3'] = rng.standard_t(3, (M, K)) * np.sqrt(1 / 3) * 0.7
fams['lognormal'] = (lambda X: (X - X.mean()) / X.std() * 0.7)(rng.lognormal(0, 1.2, (M, K)))
fams['bimodal'] = (lambda X: X / X.std() * 0.7)(np.where(rng.random((M, K)) < 0.5, -3, 3) + rng.standard_normal((M, K)))
res = {fam: {nm: qgemm(A, B0, f)[0] for nm, f in F.items()} for fam, A in fams.items()}
flips = [fam for fam in fams if (res[fam]['e4m3'] < res[fam]['e5m2']) != (BASE['e4m3'] < BASE['e5m2'])]
out(923, by_family=res, ranking_flips_vs_gauss=flips)
# 931 accumulation overflow at output cast
res = {}
for nm, f in F.items():
    row = {}
    for KK in (512, 4096, 32768):
        A = np.full((64, KK), 300.0); B = np.full((KK, 64), 300.0)
        ref = A @ B
        _, dq, kind = f.quantize(ref / (np.max(np.abs(ref)) / f.max_finite))
        row[str(KK)] = {'true_max': float(np.abs(ref).max()), 'fp32_max': 3.4e38,
                        'output_cast_needed_scale': float(np.max(np.abs(ref)) / f.max_finite)}
    res[nm] = row
out(931, **res)
# 932 product underflow at output cast
res = {}
for nm, f in F.items():
    row = {}
    for pm in (1e-2, 1e-3, 1e-4, 1e-5):
        A = rng.standard_normal((64, 512)) * pm; B = rng.standard_normal((512, 64)) * pm
        ref = A @ B
        sc = np.max(np.abs(ref)) / f.max_finite
        _, dq, _ = f.quantize(ref / sc)
        row[str(pm)] = {'rel_err_unit_scale_cast': float(np.linalg.norm(f.quantize(ref)[1] - ref) / np.linalg.norm(ref)),
                        'rel_err_amax_scale_cast': float(np.linalg.norm(dq * sc - ref) / np.linalg.norm(ref)),
                        'zeroed_frac_unit_scale': float((f.quantize(ref)[1] == 0).mean())}
    res[nm] = row
out(932, **res)
# 933 cancellation-heavy
res = {}
for nm, f in F.items():
    A = A0.copy(); A[:, K // 2:] = -A[:, :K // 2] + 0.01 * rng.standard_normal((M, K // 2))
    rel, err, ref, _, _ = qgemm(A, B0, f)
    res[nm] = {'relL2_global': rel, 'median_per_output_rel_err': float(np.median(np.abs(err) / np.maximum(np.abs(ref), 1e-9))),
               'abs_err_rms': float(np.sqrt((err ** 2).mean())), 'ref_rms': float(np.sqrt((ref ** 2).mean()))}
out(933, **res, ordinary=BASE)
# 934 powers of two (cast level, scale 1)
res = {}
for nm, f in F.items():
    x = 2.0 ** rng.integers(-6, 3, 200000) * np.sign(rng.standard_normal(200000))
    _, dq, _ = f.quantize(x)
    xn = x * 1.03
    _, dqn, _ = f.quantize(xn)
    res[nm] = {'pow2_err': float(np.linalg.norm(dq - x) / np.linalg.norm(x)),
               'near_pow2_err': float(np.linalg.norm(dqn - xn) / np.linalg.norm(xn))}
out(934, **res)
# 935 scale factor pushes borderline inputs over
res = {}
for nm, f in F.items():
    x = np.full(100000, f.max_finite * 0.97)
    row = {}
    for sf in (0.9, 1.0, 1.05, 1.2):
        _, dq, kind = f.quantize(x / sf)
        row[str(sf)] = {'clipped_or_inf_frac': float((kind != 0).mean()) if f.specials == 'ieee' else float((np.abs(x / sf) > f.max_finite).mean())}
    res[nm] = row
out(935, **res)
# 936 neither-scale-works distribution
res = {}
for nm, f in F.items():
    A = np.concatenate([rng.standard_normal((M, K // 2)) * 1e-3, rng.standard_normal((M, K // 2)) * 30], axis=1)
    best = (1e9, None)
    for sf in np.geomspace(1e-4, 1e2, 25):
        rel = qgemm(A, B0, f, scaleA=float(sf))[0]
        if rel < best[0]: best = (rel, float(sf))
    res[nm] = {'best_scale_err': best[0], 'best_scale': best[1],
               'small_only_err': qgemm(A[:, :K // 2], B0[:K // 2], f)[0],
               'large_only_err': qgemm(A[:, K // 2:], B0[K // 2:], f)[0]}
out(936, **res)
# 937 batch-mate contamination (shared row-group amax over rows)
res = {}
for nm, f in F.items():
    A = A0.copy()
    rel_clean, err_c, ref_c, _, _ = qgemm(A, B0, f)
    A2 = A0.copy(); A2[0] *= 500
    # shared scale across ALL rows (tensor) already couples them; measure clean rows only
    rel2, err2, ref2, _, _ = qgemm(A2, B0, f)
    res[nm] = {'clean_rows_err_alone': float(np.linalg.norm(err_c[1:]) / np.linalg.norm(ref_c[1:])),
               'clean_rows_err_with_outlier_row': float(np.linalg.norm(err2[1:]) / np.linalg.norm(ref2[1:])),
               'row_mode_with_outlier': float(np.linalg.norm(qgemm(A2, B0, f, 'row')[1][1:]) / np.linalg.norm(ref2[1:]))}
out(937, **res)
# 938 amax estimation window (stationary)
res = {}
for nm, f in F.items():
    row = {}
    for w in (1, 4, 16, 64, 256):
        s = np.max(np.abs(A0[:w])) / f.max_finite
        row[str(w)] = qgemm(A0, B0, f, scaleA=float(s))[0]
    res[nm] = row
out(938, **res)
# 944 two-component mixture, moderate rare component
res = {}
for w in (0.01, 0.05, 0.1, 0.25, 0.5):
    A = A0.copy(); sel = rng.random((M, K)) < w; A[sel] = rng.standard_normal(sel.sum()) * 2.1
    res[str(w)] = {nm: qgemm(A, B0, f)[0] for nm, f in F.items()}
out(944, by_weight=res, clean=BASE)
# 945 worst-case rounding positions (cast level)
res = {}
for nm, f in F.items():
    v = f.vals; mid = (v[:-1] + v[1:]) / 2
    xm = np.tile(mid, 300)[:150000]
    _, dqm, _ = f.quantize(xm)
    xu = np.sort(rng.random(150000) * 2)
    xu = xu / xu.max() * 2
    _, dqu, _ = f.quantize(xu)
    res[nm] = {'midpoint_rms_err': float(np.sqrt(((dqm - xm) ** 2).mean())),
               'uniform_rms_err': float(np.sqrt(((dqu - xu) ** 2).mean()))}
out(945, **res)
# 946 alignment of large values across operands
res = {}
for nm, f in F.items():
    As = np.sort(np.abs(A0), axis=1) * np.sign(A0)
    Bs = np.sort(np.abs(B0), axis=0) * np.sign(B0)
    Ba = Bs[::-1, :]
    res[nm] = {'aligned': qgemm(As, Bs, f)[0], 'anti_aligned': qgemm(As, Ba, f)[0], 'unaligned': BASE[nm]}
out(946, **res)
# 947 huge per row scattered vs aligned column (block32)
res = {}
A = A0.copy()
for i in range(M): A[i, (i * 7) % K] *= 300
Aa = A0.copy(); Aa[:, 42] *= 300
out(947, **{nm: {'scattered_block32': qgemm(A, B0, f, 'block32')[0], 'aligned_block32': qgemm(Aa, B0, f, 'block32')[0],
                 'scattered_tensor': qgemm(A, B0, f)[0], 'aligned_tensor': qgemm(Aa, B0, f)[0]} for nm, f in F.items()})
# 948 discrete clusters vs continuous matched extremes
res = {}
centers = rng.standard_normal(32) * 1.5
Ad = centers[rng.integers(0, 32, (M, K))] + 0.05 * rng.standard_normal((M, K))
Ac = rng.standard_normal((M, K)); Ac = Ac / Ac.std() * Ad.std()
out(948, **{nm: {'discrete_clusters': qgemm(Ad, B0, f)[0], 'continuous_matched': qgemm(Ac, B0, f)[0]} for nm, f in F.items()})
print('ALL DONE', flush=True)
