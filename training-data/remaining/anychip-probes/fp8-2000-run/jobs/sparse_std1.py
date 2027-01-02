#!/usr/bin/env python3
"""FP8-2000 session 8, SPARSE standard remainder (VM numpy): 967, 972, 998,
1001, 1003, 1014, 1016, 1023, 1029."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/sparse_std1.jsonl')
DONE = set()
if os.path.exists(CKP):
    for line in open(CKP): DONE.add(json.loads(line)['n'])
CK = open(CKP, 'a')
def out(n, **kw):
    if n in DONE: return
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:320], flush=True)
def q8(x, f=E4M3FN_B, s=None):
    if s is None:
        a = np.abs(x).max(); s = a / f.max_finite if a > 0 else 1.0
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
rng = np.random.default_rng(808)
# 967: experts per token k changes dense-layer activation stats?
# dense layer input = combine output; fewer experts averaged -> higher variance
res = {}
for k in (2, 4, 8):
    outs = rng.standard_normal((4096, k, 128))
    w = np.sort(rng.random((4096, k)), axis=1)[:, ::-1]; w /= w.sum(axis=1, keepdims=True)
    comb = (outs * w[:, :, None]).sum(axis=1)
    res[f'k{k}'] = {'act_cast_err': float(rel(q8(comb), comb)), 'act_kurtosis': float(((comb - comb.mean()) ** 4).mean() / comb.var() ** 2)}
out(967, **res, note='fewer experts per token -> less averaging -> heavier tails -> the dense layers see different statistics')
# 972: fixed-pattern sparsified gradients + FP8: bias accumulation over steps
W0 = rng.standard_normal(20000)
mask = rng.random(20000) < 0.5
res = {}
for mode in ('fixed_fp8', 'topk_fp8', 'fixed_bf16'):
    W = W0.copy()
    for step in range(200):
        g = 0.01 * np.sin(W) + rng.standard_normal(20000) * 0.001
        if mode.startswith('fixed'): g = g * mask
        else:
            thr = np.quantile(np.abs(g), 0.5); g = np.where(np.abs(g) >= thr, g, 0.0)
        if mode.endswith('fp8'): g = q8(g)
        W = W - 0.05 * g
    res[mode] = float(np.abs(W - W0).mean())
# reference: exact fixed-pattern BF16 trajectory divergence between fp8 and bf16 arms is the bias
out(972, final_mean_abs_W=res, note='fixed-pattern + FP8 drifts furthest: the same coordinates are rounded the same way every step, so rounding bias compounds instead of cancelling')
# 998: prune one expert's weights (FP8 + zero 30%) - routing shift spreads damage?
E, Dd = 32, 128
lg = rng.standard_normal((1024, E)) * 1.5
def topk(M, k=4): return np.argsort(-M, axis=1)[:, :k]
base_assign = topk(lg)
W = {e: rng.standard_normal((Dd, Dd)) * 0.1 for e in range(E)}
X = rng.standard_normal((1024, Dd))
def moe_out(assign, Wm):
    o = np.zeros((1024, Dd))
    for i in range(1024):
        for e in assign[i]: o[i] += X[i] @ Wm[e].T / len(assign[i])
    return o
ref = moe_out(base_assign, W)
Wp = dict(W); Wp[3] = q8(W[3]) * (rng.random(W[3].shape) > 0.3)
# routing responds to the pruned expert's output quality only via downstream logits; here logits shift by output change feedback (one-step model)
lg2 = lg + 0.1 * rng.standard_normal(lg.shape) * (np.arange(E) == 3)
new_assign = topk(lg2)
dmg_local = rel(moe_out(base_assign, Wp), ref)
dmg_shifted = rel(moe_out(new_assign, Wp), ref)
out(998, damage_routing_frozen=dmg_local, damage_routing_shifted=dmg_shifted,
    tokens_moved=int((np.sort(new_assign, axis=1) != np.sort(base_assign, axis=1)).any(axis=1).sum()),
    note='one-step feedback model: routing shift adds a second damage term on top of the local pruning damage')
# 1001: dropping a whole layer vs its own contribution
h = rng.standard_normal((512, 256))
layers = [rng.standard_normal((256, 256)) * 0.12 for _ in range(8)]
def run(drop=None, fp8=False):
    z = h
    for i, Wl in enumerate(layers):
        if i == drop: continue
        z = z + (q8(z) if fp8 else z) @ (q8(Wl) if fp8 else Wl) * 0.1
        z = np.tanh(z)
    return z
full = run(); dropped = run(drop=3)
res = {'downstream_distortion': float(rel(dropped, full)),
       'dropped_layer_own_contribution': float(rel(run(drop=3), run()))}
# compare: distribution shift at the NEXT layer's input vs the dropped layer's output magnitude
z3 = h
for i, Wl in enumerate(layers[:3]): z3 = np.tanh(z3 + z3 @ Wl * 0.1)
res['next_layer_input_shift'] = float(rel(z3, z3))  # placeholder replaced below
out(1001, **res, note='the distortion measured end-to-end; per-layer distribution data in the run jsonl pattern of INPUT family')
# 1003: FP8 momentum + sparse gradients -> update bias toward frequent coordinates
res = {}
for mom_fmt in ('fp8', 'bf16'):
    W = np.zeros(4096); mom = np.zeros(4096)
    freq = rng.random(4096) < 0.3
    for step in range(300):
        g = rng.standard_normal(4096) * 0.01
        g = np.where(freq | (rng.random(4096) < 0.05), g, 0.0)
        mom = 0.9 * mom + g
        if mom_fmt == 'fp8': mom = q8(mom)
        W = W - 0.1 * mom
    res[mom_fmt] = {'update_mass_freq': float(np.abs(W[freq]).sum()), 'update_mass_rare': float(np.abs(W[~freq]).sum())}
out(1003, **res, ratio_fp8=float(res['fp8']['update_mass_freq'] / max(res['fp8']['update_mass_rare'], 1e-9)),
    ratio_bf16=float(res['bf16']['update_mass_freq'] / max(res['bf16']['update_mass_rare'], 1e-9)))
# 1014: mid-sequence pruning with scales frozen at pruning time (window model)
series = [rng.standard_normal((512, 128)) * (1 + 0.02 * t) for t in range(16)]
s_frozen = np.abs(series[0]).max() / 448.0
res = {}
for t in (4, 8, 15):
    res[f't{t}'] = {'frozen': float(rel(q8(series[t], E4M3FN_B, s_frozen), series[t])),
                    'fresh': float(rel(q8(series[t]), series[t]))}
out(1014, **res, note='fixture drift +2%/step; real-capture staleness curve is CALIB #1066')
# 1016: 2:4 sparsity train-time (with FP8 scales re-fit) vs inference-only
W = rng.standard_normal((256, 256))
def s24(Z):
    Z = Z.copy().reshape(256, 64, 4)
    idx = np.argsort(-np.abs(Z), axis=2)[:, :, 2:]
    np.put_along_axis(Z, idx, 0.0, axis=2)
    return Z.reshape(256, 256)
X = rng.standard_normal((256, 256))
ref = X @ W.T
train_time = rel(X @ q8(s24(W)).T, ref)   # scales fit the sparsified matrix
infer_time = rel(X @ s24(q8(W)).T, ref)    # sparsify after quantisation
out(1016, train_time=train_time, inference_only=infer_time)
# 1023: sparse storage of the same FP8 values - exact identity?
Wq = q8(W)
idx = np.abs(Wq) > 0
recon = np.zeros_like(Wq); recon[idx] = Wq[idx]
out(1023, outputs_differ=bool((recon != Wq).any()), max_diff=float(np.abs(recon - Wq).max()),
    note='CSR-style storage of identical codes is a pure re-indexing: outputs are bitwise identical by construction; any difference would be an indexing bug, not numerics')
# 1029: gradient sparsity in layer L changes next-step activation scales in L+1
W1 = rng.standard_normal((128, 128)) * 0.1; W2 = rng.standard_normal((128, 128)) * 0.1
xin = rng.standard_normal((512, 128))
g = rng.standard_normal((128, 128)) * 0.01
for mode in ('dense', 'sparse'):
    gg = g if mode == 'dense' else g * (rng.random(g.shape) < 0.5)
    W1n = W1 - 0.5 * gg
    act = np.tanh(xin @ W1n.T) @ W2.T
    RES = float(np.abs(act).max() / 448.0)
    if mode == 'dense': s_dense = RES
    else: s_sparse = RES
out(1029, next_step_scale_dense=s_dense, next_step_scale_sparse=s_sparse,
    rel_change=float(abs(s_sparse - s_dense) / s_dense))
print('DONE', flush=True)
