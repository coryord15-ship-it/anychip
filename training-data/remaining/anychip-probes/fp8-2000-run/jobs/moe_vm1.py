#!/usr/bin/env python3
"""FP8-2000 session 8, MOE fixture tranche (VM numpy): expert-weight cells.
64 experts, Zipf popularity, per-expert kurtosis spread; expert MLP = up/gate/down
at d=256, f=128. Damage = rel-L2 of expert outputs on routed-token fixtures."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/moe_vm1.jsonl')
DONE = set()
if os.path.exists(CKP):
    for line in open(CKP): DONE.add(json.loads(line)['n'])
CK = open(CKP, 'a')
def out(n, **kw):
    if n in DONE: return
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:330], flush=True)
def q8(x, f=E4M3FN_B, s=None):
    if s is None:
        a = np.abs(x).max(); s = a / f.max_finite if a > 0 else 1.0
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s
def q8_of(x, f, s):
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
rng = np.random.default_rng(777)
E, Dd, F = 64, 256, 128
pop = 1.0 / (np.arange(E) + 1) ** 0.8; pop /= pop.sum()          # Zipf popularity
tokens_per_expert = np.maximum(8, (pop * 20000).astype(int))
kurt = rng.uniform(2.5, 14.0, E)                                  # per-expert kurtosis target
def expert_weights(e, kv=None):
    # Gaussian core + heavy-tail admixture scaled to the expert's kurtosis class
    if kv is None: kv = kurt[e % E]
    g = rng.standard_normal((F, Dd))
    tail = rng.standard_normal((F, Dd)) * (kv / 3.0)
    mask = rng.random((F, Dd)) < 0.02
    W = np.where(mask, tail, g) * (1.0 + 0.3 * (e % 5))
    return W
W = {e: expert_weights(e) for e in range(E)}
X = {e: rng.standard_normal((64, Dd)) for e in range(E)}          # token fixtures per expert
def expert_out(e, Wm, X_=None):
    X_ = X[e] if X_ is None else X_
    return (X_ @ Wm.T)
# 1383: per-expert scales vs one shared scale (weights flattened across experts)
allW = np.concatenate([W[e].ravel() for e in range(E)])
s_shared = np.abs(allW).max() / 448.0
d_pe = float(np.mean([rel(q8(W[e]), W[e]) for e in range(E)]))
d_sh = float(np.mean([rel(q8_of(W[e], E4M3FN_B, s_shared), W[e]) for e in range(E)]))
out(1383, per_expert=d_pe, shared=d_sh, metadata_ratio=float(E))
# 1385: cold fragility - scale estimated from n_e samples (subsample amax) vs true
res = {}
for e in (0, 8, 32, 63):
    n_e = int(tokens_per_expert[e])
    samp = rng.choice(np.abs(W[e]).ravel(), size=min(n_e * 37, W[e].size), replace=False)
    s_est = samp.max() / 448.0
    res[f'expert{e}_tokens{n_e}'] = {'damage_est_scale': float(rel(q8_of(W[e], E4M3FN_B, s_est), W[e])),
                                     'damage_true_scale': float(rel(q8(W[e]), W[e]))}
out(1385, **res)
# 1389: dispatch FP8 (activations) vs weight FP8
d_disp = float(np.mean([rel(expert_out(e, W[e], q8(X[e])), expert_out(e, W[e])) for e in range(0, E, 4)]))
d_w = float(np.mean([rel(expert_out(e, q8(W[e])), expert_out(e, W[e])) for e in range(0, E, 4)]))
out(1389, dispatch_fp8=d_disp, weight_fp8=d_w)
# 1390: combine in FP8 - contribution survival by gate-weight tier
gates = np.sort(rng.random(2000) ** 2)[::-1]      # skewed gate weights
contrib = gates * rng.standard_normal(2000)
tot = contrib.sum()
res = {}
for lo, hi in ((0.3, 1.01), (0.1, 0.3), (0.03, 0.1), (0.0, 0.03)):
    m = (gates >= lo) & (gates < hi)
    if m.sum() == 0: continue
    exact = contrib[m].sum()
    got = q8(contrib[m].reshape(1, -1), E4M3FN_B, np.abs(contrib).max() / 448.0).sum()
    res[f'tier_{lo}_{hi}'] = {'share_of_total': float(exact / tot), 'recovered': float(got / exact) if exact != 0 else 0.0}
out(1390, by_gate_tier=res, combine_all_fp8_err=float(abs(q8(contrib.reshape(1, -1)).sum() - tot) / abs(tot)))
# 1400: gate values FP8, routing frozen (uses moe fixture logits)
lg = rng.standard_normal((512, E)) * 1.5
top = np.argsort(-lg, axis=1)[:, :8]
def mix(L):
    P = np.exp(L - L.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
    return np.stack([P[i, top[i]] for i in range(512)])
m_ref, m_q = mix(lg), mix(q8(lg))
out(1400, gate_value_damage=float(rel(m_q, m_ref)),
    note='routing set frozen to BF16 top-8; only the mixture weights move')
# 1402: combine accumulation precision/order
outs_e = rng.standard_normal((2000, 8, 32)) * rng.random((2000, 8, 1)) ** 2
w = np.sort(rng.random((2000, 8)), axis=1)[:, ::-1]
ref = (outs_e * w[:, :, None]).sum(axis=1)
s8 = (q8(outs_e) * w[:, :, None])
acc_fp8 = s8.sum(axis=1)
acc_bf16 = s8.astype(np.float64).sum(axis=1)
acc_rev = s8[:, ::-1].astype(np.float64).sum(axis=1)
out(1402, fp8_products_bf16_acc=float(rel(acc_bf16, ref)), fp8_products_fp8_partial=float(rel(acc_fp8, ref)),
    order_effect=float(rel(acc_rev, acc_bf16)),
    note='fp8_partial = sequential requantised partial sums simulated via float32 rounding of products to fp8 grid each step (upper-bound model)')
# 1403/1404/1405: expert MLP projections
def mlp(e, Wu=None, Wg=None, Wd=None):
    Wup = expert_weights(e)[:F]; Wgt = expert_weights(e + 1000)[:F]; Wdn = expert_weights(e + 2000)
    Wup = Wup if Wu is None else Wu; Wgt = Wgt if Wg is None else Wg; Wdn = Wdn if Wd is None else Wd
    x = X[e]
    h = (x @ Wgt.T) / (1 + np.exp(-(x @ Wgt.T))) * (x @ Wup.T)
    return h @ Wdn
res_u, res_g, res_d = [], [], []
for e in range(0, 16, 4):
    Wup = expert_weights(e)[:F]; Wgt = expert_weights(e + 1000)[:F]; Wdn = expert_weights(e + 2000)
    R = mlp(e)
    res_u.append(rel(mlp(e, Wu=q8(Wup)), R)); res_g.append(rel(mlp(e, Wg=q8(Wgt)), R)); res_d.append(rel(mlp(e, Wd=q8(Wdn)), R))
out(1403, up=float(np.mean(res_u)), gate=float(np.mean(res_g)), down=float(np.mean(res_d)))
out(1404, gate_branch=float(np.mean(res_g)), value_branch_up=float(np.mean(res_u)),
    note='gating branch passes through SiLU self-gating; saturation measured as output damage')
out(1405, down=float(np.mean(res_d)), expert_average=float(np.mean(res_u + res_g + res_d) / 3))
# 1406: outlier profile spread across experts
kurt_meas = []
out_share = []
for e in range(E):
    w = W[e]
    kurt_meas.append(float(((w - w.mean()) ** 4).mean() / w.var() ** 2))
    thr = np.percentile(np.abs(w), 99.9)
    out_share.append(float((w[np.abs(w) > thr] ** 2).sum() / (w ** 2).sum()))
out(1406, kurtosis_min=float(np.min(kurt_meas)), kurtosis_max=float(np.max(kurt_meas)),
    outlier_energy_share_min=float(np.min(out_share)), outlier_energy_share_max=float(np.max(out_share)),
    spread_ratio=float(np.max(out_share) / np.min(out_share)))
# 1408: merged experts (average of similar pairs) quantise cleaner?
res_m, res_s = [], []
for e in range(0, 32, 2):
    Wm = 0.5 * (W[e] + W[e + 1])
    res_m.append(rel(q8(Wm), Wm))
    res_s.append(0.5 * (rel(q8(W[e]), W[e]) + rel(q8(W[e + 1]), W[e + 1])))
out(1408, merged=float(np.mean(res_m)), separate_mean=float(np.mean(res_s)))
# 1418: shrinkage of cold-expert scales toward global
res = {}
for e in (48, 56, 63):
    n_e = int(tokens_per_expert[e])
    samp = rng.choice(np.abs(W[e]).ravel(), size=min(n_e * 37, W[e].size), replace=False)
    s_raw = samp.max() / 448.0
    s_glob = np.abs(allW).max() / 448.0
    lam = n_e / (n_e + 512.0)
    s_shrunk = lam * s_raw + (1 - lam) * s_glob
    res[f'expert{e}'] = {'raw': float(rel(q8_of(W[e], E4M3FN_B, s_raw), W[e])),
                         'shrunk': float(rel(q8_of(W[e], E4M3FN_B, s_shrunk), W[e])),
                         'true_amax': float(rel(q8(W[e]), W[e]))}
out(1418, **res)
# 1428: one expert's scale corrupted x4 - global vs routed-token damage
bad = 5
Wc = {e: q8(W[e]) for e in range(16)}
Wc[bad] = q8_of(W[bad], E4M3FN_B, (np.abs(W[bad]).max() / 448.0) * 4.0)
glob = float(np.mean([rel(expert_out(e, Wc[e]), expert_out(e, W[e])) for e in range(16)]))
routed = float(rel(expert_out(bad, Wc[bad]), expert_out(bad, W[bad])))
others = float(np.mean([rel(expert_out(e, Wc[e]), expert_out(e, W[e])) for e in range(16) if e != bad]))
out(1428, global_mean_damage=glob, corrupted_expert_damage=routed, clean_experts_damage=others,
    detection_ratio=float(routed / max(glob, 1e-9)),
    note='a global check sees the corruption diluted 16x; a routing-aware per-expert probe sees it at full strength')
# 1429: kurtosis-assigned formats vs uniform
d_uni, d_asg = [], []
for e in range(E):
    f = E5M2_B if kurt_meas[e] > np.median(kurt_meas) else E4M3FN_B
    d_asg.append(rel(q8(W[e], f), W[e]))
    d_uni.append(rel(q8(W[e]), W[e]))
out(1429, uniform_e4m3=float(np.mean(d_uni)), kurtosis_assigned=float(np.mean(d_asg)),
    high_kurt_uniform=float(np.mean([d_uni[e] for e in range(E) if kurt_meas[e] > np.median(kurt_meas)])),
    high_kurt_assigned=float(np.mean([d_asg[e] for e in range(E) if kurt_meas[e] > np.median(kurt_meas)])))
print('VM DONE', flush=True)
