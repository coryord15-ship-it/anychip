#!/usr/bin/env python3
"""FP8-2000 session 8, SPARSE part 3 (VM numpy): order/allocation/adversarial cells."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/sparse_vm1.jsonl')
DONE = set()
if os.path.exists(CKP):
    for line in open(CKP): DONE.add(json.loads(line)['n'])
CK = open(CKP, 'a')
def out(n, **kw):
    if n in DONE: return
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:340], flush=True)
def q(x, f, s=None):
    if s is None:
        a = np.abs(x).max(); s = a / f.max_finite if a > 0 else 1.0
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s, s
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
def gerr(A, B, f):
    Aq, _ = q(A, f); Bq, _ = q(B, f); return rel(Aq @ Bq, A @ B)
rng = np.random.default_rng(2024)
F = {'e4m3': E4M3FN_B, 'e5m2': E5M2_B}
A = rng.standard_normal((256, 512)) * 0.7
B = rng.standard_normal((512, 256)) * 0.5
BASE = {nm: gerr(A, B, f) for nm, f in F.items()}
# 991 prune-then-quantise vs quantise-then-prune (50% magnitude)
thr = np.percentile(np.abs(B), 50)
m = np.abs(B) >= thr
res = {}
for nm, f in F.items():
    e1 = gerr(A, np.where(m, B, 0.0), f)
    Bq, _ = q(B, f)
    e2 = rel(q(A, f)[0] @ np.where(m, Bq, 0.0), A @ np.where(m, B, 0.0))
    res[nm] = {'prune_first': e1, 'quantise_first': e2}
out(991, **res)
# 992 dense-calibrated scales applied post-pruning
res = {}
for rate in (0.3, 0.5, 0.7):
    m = rng.random(B.shape) >= rate
    Bs = B * m
    row = {}
    for nm, f in F.items():
        _, s_dense = q(B, f)
        Aq, _ = q(A, f); Bq_stale, _ = q(Bs, f, s_dense); Bq_fit, _ = q(Bs, f)
        row[nm] = {'stale': rel(Aq @ Bq_stale, A @ Bs), 'refit': rel(Aq @ Bq_fit, A @ Bs)}
    res[str(rate)] = row
out(992, by_rate=res)
# 993 recalibration recovery: stale -> scale-only refit -> full (both operands refit = 992 refit); add A-side too
res = {}
m = rng.random(B.shape) >= 0.5; Bs = B * m
for nm, f in F.items():
    _, sB = q(B, f)
    Aq, _ = q(A, f); Bq_stale, _ = q(Bs, f, sB); Bq_fit, _ = q(Bs, f)
    res[nm] = {'stale': rel(Aq @ Bq_stale, A @ Bs), 'scale_refit': rel(Aq @ Bq_fit, A @ Bs),
               'recovered_share': float((rel(Aq @ Bq_stale, A @ Bs) - rel(Aq @ Bq_fit, A @ Bs)) / max(rel(Aq @ Bq_stale, A @ Bs), 1e-300))}
out(993, **res)
# 994 N:M group-local vs global (2:4)
def nm_global(X, n_, m_):
    Xf = X.reshape(X.shape[0], -1)
    keep = np.zeros_like(Xf, dtype=bool)
    idx = np.argsort(-np.abs(Xf), axis=1)
    rows = np.arange(X.shape[0])[:, None]
    keep[rows, idx[:, :Xf.shape[1] * n_ // m_]] = True
    return keep.reshape(X.shape)
def nm_local(X, n_, m_):
    Xg = X.reshape(X.shape[0], -1, m_)
    idx = np.argsort(-np.abs(Xg), axis=2)
    keep = np.zeros_like(Xg, dtype=bool)
    np.put_along_axis(keep, idx[:, :, :n_], True, axis=2)
    return keep.reshape(X.shape)
out(994, group_local={nm: gerr(A, B * nm_local(B, 2, 4), f) for nm, f in F.items()},
    global_pattern={nm: gerr(A, B * nm_global(B, 2, 4), f) for nm, f in F.items()}, dense=BASE)
# 995 2:4 in e4m3 vs e5m2 (each vs own dense)
out(995, e4m3_24=gerr(A, B * nm_local(B, 2, 4), E4M3FN_B), e4m3_dense=BASE['e4m3'],
    e5m2_24=gerr(A, B * nm_local(B, 2, 4), E5M2_B), e5m2_dense=BASE['e5m2'])
# 996 per-row error spread vs sparsity
res = {}
for rate in (0.0, 0.5, 0.9):
    m = rng.random(B.shape) >= rate
    Bs = B * m
    Aq, _ = q(A, E4M3FN_B); Bq, _ = q(Bs, E4M3FN_B)
    E = Aq @ Bq - A @ Bs
    per_row = np.sqrt((E ** 2).mean(axis=1)) / np.maximum(np.sqrt(( (A @ Bs) ** 2).mean(axis=1)), 1e-300)
    res[str(rate)] = {'row_err_cv': float(per_row.std() / per_row.mean()), 'row_err_mean': float(per_row.mean())}
out(996, by_rate=res)
# 999 token dropping: scales fitted pre-drop vs post-drop on survivors
res = {}
for drop in (0.1, 0.3, 0.5):
    keep = rng.random(256) >= drop
    As = A[keep]
    row = {}
    for nm, f in F.items():
        _, s_pre = q(A, f)
        Aq_pre, _ = q(As, f, s_pre); Aq_post, _ = q(As, f)
        Bq, _ = q(B, f)
        row[nm] = {'pre_drop_scale': rel(Aq_pre @ Bq, As @ B), 'post_drop_scale': rel(Aq_post @ Bq, As @ B)}
    res[str(drop)] = row
out(999, by_drop=res)
# 1000 head pruning x scale scope: 8 heads over K, prune 2/4 heads
res = {}
H = 8; hk = 512 // H
for nprune in (2, 4):
    keep = np.ones(512, dtype=bool); keep[:nprune * hk] = False
    As, Bs = A[:, keep], B[keep]
    Aq_t, _ = q(As, E4M3FN_B)
    Aq_h = np.empty_like(As)
    for h in range(H - nprune):
        seg = slice(h * hk, (h + 1) * hk); Aq_h[:, seg], _ = q(As[:, seg], E4M3FN_B)
    Bq, _ = q(Bs, E4M3FN_B)
    res[str(nprune)] = {'shared_scale': rel(Aq_t @ Bq, As @ Bs), 'per_head_scale': rel(Aq_h @ Bq, As @ Bs)}
out(1000, by_heads_pruned=res)
# 1002 vocabulary pruning: embedding-like matrix (heavy-tailed rows), prune 50% rows (tokens)
E = rng.standard_normal((4096, 256)) * np.exp(rng.standard_normal((4096, 1)) * 0.8)
keep = rng.random(4096) >= 0.5
Es = E[keep]
_, s_pre = q(E, E4M3FN_B)
Eq_pre, _ = q(Es, E4M3FN_B, s_pre); Eq_post, _ = q(Es, E4M3FN_B)
out(1002, pre_prune_scale_err=float(np.linalg.norm(Eq_pre - Es) / np.linalg.norm(Es)),
    post_prune_scale_err=float(np.linalg.norm(Eq_post - Es) / np.linalg.norm(Es)),
    dense_err=float(np.linalg.norm(q(E, E4M3FN_B)[0] - E) / np.linalg.norm(E)))
# 1004 per-layer optimal rate spread: layers = matrices with different tail weights
res = {}
for li, tail in enumerate((0.5, 1.0, 2.0, 4.0)):
    Al = rng.standard_normal((256, 512)) * 0.7 * np.exp(rng.standard_normal((1, 512)) * tail / 4)
    errs = {}
    for rate in (0.0, 0.3, 0.5, 0.7, 0.9):
        m = rng.random(B.shape) >= rate
        errs[str(rate)] = gerr(Al, B * m, E4M3FN_B)
    best = min(errs, key=errs.get)
    res[f'layer{li}_tail{tail}'] = {'errs': errs, 'best_rate_within_1pct_of_dense': best}
out(1004, **res)
# 1005 error-driven vs magnitude-driven allocation (two halves, total rate 50%)
A1 = rng.standard_normal((256, 256)) * 0.7                      # calm half
A2 = rng.standard_normal((256, 256)) * np.exp(rng.standard_normal((1, 256)))  # wild half
Acat = np.concatenate([A1, A2], axis=1); Bcat = rng.standard_normal((512, 256)) * 0.5
def alloc_err(m1, m2):
    return gerr(np.concatenate([A1 * m1, A2 * m2], axis=1), Bcat, E4M3FN_B)
r = rng.random((256, 256))
e_mag = alloc_err(r >= 0.5, r >= 0.5)  # placeholder replaced below
m_mag1 = np.abs(A1) >= np.percentile(np.abs(A1), 50); m_mag2 = np.abs(A2) >= np.percentile(np.abs(A2), 50)
e_mag = alloc_err(m_mag1, m_mag2)
# error-driven: keep more of the wild half (spend budget where quantisation error concentrates)
m_err1 = rng.random((256, 256)) >= 0.7; m_err2 = rng.random((256, 256)) >= 0.3
e_err = alloc_err(m_err1, m_err2)
out(1005, magnitude_driven=float(e_mag), error_driven=float(e_err),
    nnz_mag=int(m_mag1.sum() + m_mag2.sum()), nnz_err=int(m_err1.sum() + m_err2.sum()))
# 1006 mask seed spread vs rate step
errs = [gerr(A, B * (rng.random(B.shape) >= 0.5), E4M3FN_B) for _ in range(12)]
out(1006, seed_mean=float(np.mean(errs)), seed_std=float(np.std(errs)),
    rate_step_50_to_60=float(gerr(A, B * (rng.random(B.shape) >= 0.6), E4M3FN_B) - np.mean(errs)))
# 1007 adversarial sparsity: zero the scale groups with the largest values
Aq_groups = np.abs(A).reshape(256, 16, 32).max(axis=2)
adv = np.ones((256, 512), dtype=bool)
for i in range(256):
    worst = np.argsort(-Aq_groups[i])[:8]
    for g_ in worst: adv[i, g_ * 32:(g_ + 1) * 32] = False
rnd_m = rng.random(A.shape) >= 0.5
out(1007, adversarial=gerr(A * adv, B, E4M3FN_B), random=gerr(A * rnd_m, B, E4M3FN_B), dense=BASE['e4m3'])
# 1008 sparsity concentrated in outlier vs bulk channels
amax_ch = np.abs(A).max(axis=0); out_ch = amax_ch > np.percentile(amax_ch, 90)
res = {}
for mode in ('outlier', 'bulk', 'even'):
    m = np.ones_like(A, dtype=bool)
    if mode == 'outlier': m[:, out_ch] = rng.random((256, int(out_ch.sum()))) >= (0.5 * 512 / int(out_ch.sum()))
    elif mode == 'bulk': m[:, ~out_ch] = rng.random((256, int((~out_ch).sum()))) >= (0.5 * 512 / int((~out_ch).sum()))
    else: m = rng.random(A.shape) >= 0.5
    res[mode] = {'err': gerr(A * m, B, E4M3FN_B), 'nnz': int(m.sum())}
out(1008, **res)
# 1009 padding zeros contaminate shared scales
res = {}
for pad in (0.0, 0.25, 0.5, 0.75):
    nreal = int(256 * (1 - pad))
    Ap = A.copy(); Ap[nreal:] = 0.0
    # padded rows carry large values in the padding region simulation: padding tokens with big amax
    Ap[nreal:, :] = rng.standard_normal((256 - nreal, 512)) * 30 if nreal < 256 else Ap[nreal:, :]
    _, s_shared = q(Ap, E4M3FN_B)
    Aq_sh, _ = q(A[:nreal], E4M3FN_B, s_shared); Aq_mk, _ = q(A[:nreal], E4M3FN_B)
    Bq, _ = q(B, E4M3FN_B)
    res[str(pad)] = {'shared_scale': rel(Aq_sh @ Bq, A[:nreal] @ B), 'masked_scale': rel(Aq_mk @ Bq, A[:nreal] @ B)}
out(1009, by_pad=res)
# 1010 survivors near boundaries vs step centres
v = E4M3FN_B.vals; mid = (v[:-1] + v[1:]) / 2
res = {}
for mode in ('centres', 'boundaries'):
    src = v[1:] if mode == 'centres' else mid
    Xs = np.resize(src, 512 * 256).reshape(512, 256) * np.sign(rng.standard_normal((512, 256)))
    res[mode] = gerr(A, Xs * (np.abs(B).max() / np.abs(Xs).max()), E4M3FN_B)
out(1010, **res)
# 1011 denormal-heavy survivors
res = {}
for frac in (0.0, 0.3, 0.6, 0.9):
    Bs = B.copy().ravel()
    idx = rng.choice(Bs.size, int(Bs.size * frac), replace=False)
    Bs[idx] = rng.standard_normal(idx.size) * 0.002   # denormal-range after scaling (scale ~ amax/448)
    Bs = Bs.reshape(B.shape)
    Bq, _ = q(Bs, E4M3FN_B)
    surv = Bs != 0
    res[str(frac)] = {'survivor_rel': float(np.sqrt((((Bq - Bs) ** 2)[surv]).mean()) / np.sqrt((Bs[surv] ** 2).mean())),
                      'total': gerr(A, Bs, E4M3FN_B)}
out(1011, by_denormal_frac=res)
# 1012 KV block eviction aligned vs misaligned with scale blocks (simulated attention)
T, D = 128, 64
Qm = rng.standard_normal((T, D)) * 0.5; Km = rng.standard_normal((T, D)) * 0.5; Vm = rng.standard_normal((T, D))
S = Qm @ Km.T / math.sqrt(D); P = np.exp(S - S.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
Oref = P @ Vm
res = {}
for mode in ('aligned', 'misaligned'):
    keep = np.ones(T, dtype=bool)
    if mode == 'aligned': keep[::2] = False           # evict whole 2-blocks aligned to scale block 32? use token blocks of 16
    else: keep[1::2] = False
    Ve = Vm.copy()
    Vq = np.empty_like(Ve)
    for i in range(0, T, 16):
        blk = Ve[i:i + 16] * keep[i:i + 16, None]
        Vq[i:i + 16], _ = q(blk, E4M3FN_B)
    Pq, _ = q(P, E4M3FN_B)
    res[mode] = rel(Pq @ (Vq * keep[:, None]), Oref)
out(1012, **res)
# 1013 stale-scale share of pruning damage (rate sweep)
res = {}
for rate in (0.3, 0.5, 0.7, 0.9):
    m = rng.random(B.shape) >= rate; Bs = B * m
    _, sB = q(B, E4M3FN_B)
    Aq, _ = q(A, E4M3FN_B)
    Bq_s, _ = q(Bs, E4M3FN_B, sB); Bq_f, _ = q(Bs, E4M3FN_B)
    e_s, e_f = rel(Aq @ Bq_s, A @ Bs), rel(Aq @ Bq_f, A @ Bs)
    res[str(rate)] = {'stale': e_s, 'refit': e_f, 'stale_share_of_damage': float((e_s - e_f) / max(e_s - BASE['e4m3'], 1e-300))}
out(1013, by_rate=res, dense=BASE['e4m3'])
# 1015 sink tokens protected vs not (first 4 tokens carry the mass)
Ps = P.copy(); Ps[:, :4] *= 20; Ps /= Ps.sum(axis=1, keepdims=True)
res = {}
for mode in ('sinks_fp8', 'sinks_exact'):
    Vq, _ = q(Vm, E4M3FN_B); Pq, _ = q(Ps, E4M3FN_B)
    if mode == 'sinks_exact': Vq[:4] = Vm[:4]
    res[mode] = rel(Pq @ Vq, Ps @ Vm)
out(1015, **res)
# 1019 both operands 2:4: additive vs multiplicative compounding
e_w = gerr(A, B * nm_local(B, 2, 4), E4M3FN_B); e_a = gerr(A * nm_local(A, 2, 4), B, E4M3FN_B)
e_both = gerr(A * nm_local(A, 2, 4), B * nm_local(B, 2, 4), E4M3FN_B)
out(1019, dense=BASE['e4m3'], weight_only=e_w, act_only=e_a, both=e_both,
    additive=float(BASE['e4m3'] + (e_w - BASE['e4m3']) + (e_a - BASE['e4m3'])),
    multiplicative=float(BASE['e4m3'] * (e_w / BASE['e4m3']) * (e_a / BASE['e4m3'])))
# 1020 exact zeros through bias+scale pipeline
Az = A * (rng.random(A.shape) >= 0.5)
Aq, s = q(Az, E4M3FN_B)
out(1020, max_abs_at_zero_positions=float(np.abs(Aq[Az == 0]).max()) if (Az == 0).any() else 0.0,
    zeros_in=int((Az == 0).sum()), zeros_out_exact=int((Aq[Az == 0] == 0).sum()))
# 1021 mask leakage through scale fitting: masked positions carry huge values pre-mask
Am = A.copy(); maskpos = rng.random(A.shape) < 0.3
Am[maskpos] *= 1000
res = {}
for mode in ('fit_before_mask', 'fit_after_mask'):
    if mode == 'fit_before_mask':
        _, s = q(Am, E4M3FN_B); Aq, _ = q(np.where(maskpos, 0.0, A), E4M3FN_B, s)
    else:
        Aq, _ = q(np.where(maskpos, 0.0, A), E4M3FN_B)
    Bq, _ = q(B, E4M3FN_B)
    res[mode] = rel(Aq @ Bq, np.where(maskpos, 0.0, A) @ B)
out(1021, **res)
# 1022 double quantisation (checkpoint recompute passes the cast twice)
Aq1, _ = q(A, E4M3FN_B); Aq2, _ = q(Aq1, E4M3FN_B)
Bq, _ = q(B, E4M3FN_B)
out(1022, single=rel(Aq1 @ Bq, A @ B), double=rel(Aq2 @ Bq, A @ B),
    cast_only_single=float(np.linalg.norm(Aq1 - A) / np.linalg.norm(A)),
    cast_only_double=float(np.linalg.norm(Aq2 - A) / np.linalg.norm(A)))
# 1025 early-exit token statistics: continuing tokens under scales fitted on all vs continuers
keep = rng.random(256) >= 0.4
As = A[keep]
_, s_all = q(A, E4M3FN_B)
Aq_a, _ = q(As, E4M3FN_B, s_all); Aq_c, _ = q(As, E4M3FN_B)
Bq, _ = q(B, E4M3FN_B)
out(1025, all_token_scale=rel(Aq_a @ Bq, As @ B), continuer_scale=rel(Aq_c @ Bq, As @ B))
# 1026 FFN intermediate (wide, post-SiLU-like one-sided heavy) vs other tensors
res = {}
for tag, X in (('ffn_intermediate', np.abs(rng.standard_normal((256, 1024))) * np.exp(rng.standard_normal((256, 1024)) * 0.5)),
               ('hidden', rng.standard_normal((256, 1024)) * 0.7)):
    Bx = rng.standard_normal((1024, 256)) * 0.5
    for rate in (0.5, 0.9):
        m = rng.random(X.shape) >= rate
        res[f'{tag}_{rate}'] = {'err': gerr(X * m, Bx, E4M3FN_B), 'err_per_nnz': float(gerr(X * m, Bx, E4M3FN_B) / m.mean())}
out(1026, **res)
# 1027 pruning criterion ranking FP16 vs FP8
def gerr_f16(A, B):
    return rel(A.astype(np.float16).astype(np.float64) @ B.astype(np.float16).astype(np.float64), A @ B)
grad = np.abs(rng.standard_normal(B.shape)) * np.exp(rng.standard_normal(B.shape))
res = {}
for crit in ('magnitude', 'gradient', 'random'):
    if crit == 'magnitude': m = np.abs(B) >= np.percentile(np.abs(B), 50)
    elif crit == 'gradient': m = grad >= np.percentile(grad, 50)
    else: m = rng.random(B.shape) >= 0.5
    res[crit] = {'fp8': gerr(A, B * m, E4M3FN_B), 'fp16': gerr_f16(A, B * m)}
out(1027, **res)
# 1028 optimal scale shift for sparse weights (scale multiplier sweep)
res = {}
for rate in (0.3, 0.5, 0.7, 0.9):
    m = rng.random(B.shape) >= rate; Bs = B * m
    _, s0 = q(Bs, E4M3FN_B)
    sweep = {}
    for mult in (0.5, 0.75, 1.0, 1.5, 2.0):
        Bq, _ = q(Bs, E4M3FN_B, s0 * mult); Aq, _ = q(A, E4M3FN_B)
        sweep[str(mult)] = rel(Aq @ Bq, A @ Bs)
    res[str(rate)] = {'sweep': sweep, 'best_mult': min(sweep, key=sweep.get)}
out(1028, by_rate=res)
# 1030 rotated keep-patterns across heads
res = {}
for mode in ('identical', 'rotated'):
    errs = []
    for h in range(4):
        Qh = rng.standard_normal((64, 64)) * 0.5; Kh = rng.standard_normal((128, 64)) * 0.5; Vh = rng.standard_normal((128, 64))
        Sh = Qh @ Kh.T / 8; Ph = np.exp(Sh - Sh.max(axis=1, keepdims=True)); Ph /= Ph.sum(axis=1, keepdims=True)
        keep = np.zeros(128, dtype=bool)
        base_idx = np.arange(0, 128, 2)
        idx = base_idx if mode == 'identical' else np.roll(base_idx, h * 16)
        keep[idx] = True
        Pe, Ve = Ph[:, keep], Vh[keep]; Pe = Pe / Pe.sum(axis=1, keepdims=True)
        Pq, _ = q(Pe, E4M3FN_B); Vq, _ = q(Ve, E4M3FN_B)
        errs.append(rel(Pq @ Vq, Ph @ Vh))
    res[mode] = {'mean_err': float(np.mean(errs)), 'per_head': [float(e) for e in errs]}
out(1030, **res)
print('PART3 DONE', flush=True)
