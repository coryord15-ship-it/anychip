#!/usr/bin/env python3
"""FP8-2000 session 8, ATTN fixture tranche (VM numpy). Multi-head fixture with
per-head entropy, a sink token, and fixed outlier channels in K. Damage = relL2 of
attention output vs the float64 reference unless a cell measures otherwise."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/attn_vm1.jsonl')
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
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
rng = np.random.default_rng(20240)
H, T, D = 8, 256, 64
temps = np.array([0.5, 0.8, 1.0, 1.5, 2.5, 4.0, 7.0, 12.0])   # per-head sharpness
Q = rng.standard_normal((H, T, D)) * 0.6
K = rng.standard_normal((H, T, D)) * 0.6
K[:, :, :3] *= 6.0      # fixed outlier channels in keys
V = rng.standard_normal((H, T, D))
V[:, :, :2] *= 5.0      # outlier channels in values
def attn(Q_, K_, V_, temp=1.0, scores8=None, probs8=None, denom8=False):
    S = Q_ @ K_.transpose(0, 2, 1) / math.sqrt(D) * temp
    S[:, :, 0] += 2.0   # sink: first key boosted
    if scores8 is not None: S = scores8(S)
    mx = S.max(axis=2, keepdims=True)
    E = np.exp(S - mx)
    if probs8 is not None:
        P = E / E.sum(axis=2, keepdims=True)
        P = probs8(P)
        P = P / np.maximum(P.sum(axis=2, keepdims=True), 1e-300)
        return P @ V_
    den = E.sum(axis=2, keepdims=True)
    if denom8: den = q8(den)
    return (E / den) @ V_
REF = np.stack([attn(Q[h:h + 1], K[h:h + 1], V[h:h + 1], temps[h])[0] for h in range(H)])
def dmg(O): return float(np.mean([rel(O[h], REF[h]) for h in range(H)]))
def run(Qq=None, Kq=None, Vq=None, **kw):
    return np.stack([attn((Qq if Qq is not None else Q)[h:h + 1], (Kq if Kq is not None else K)[h:h + 1],
                          (Vq if Vq is not None else V)[h:h + 1], temps[h], **kw)[0] for h in range(H)])
# 1282 Q+K pair vs solo sum
dQ = dmg(run(Qq=q8(Q))); dK = dmg(run(Kq=q8(K))); dQK = dmg(run(Qq=q8(Q), Kq=q8(K)))
out(1282, solo_Q=dQ, solo_K=dK, pair=dQK, sum_of_solos=dQ + dK, interaction=dQK - (dQ + dK))
# 1283 K+V: ranking preserved, direction corrupted?
O = run(Kq=q8(K), Vq=q8(V))
Sref = np.stack([Q[h] @ K[h].T / math.sqrt(D) * temps[h] for h in range(H)])
Sq = np.stack([Q[h] @ q8(K)[h].T / math.sqrt(D) * temps[h] for h in range(H)])
top_match = float(np.mean([len(set(np.argsort(-Sref[h, i])[:8]) & set(np.argsort(-Sq[h, i])[:8])) / 8
                           for h in range(H) for i in range(0, T, 32)]))
cos = float(np.mean([np.sum(O[h] * REF[h]) / (np.linalg.norm(O[h]) * np.linalg.norm(REF[h])) for h in range(H)]))
out(1283, top8_match=top_match, output_cos=cos, damage=dmg(O))
# 1284 scores-only FP8
out(1284, scores_only=dmg(run(scores8=lambda S: q8(S))), full_fp8=dmg(run(Qq=q8(Q), Kq=q8(K), Vq=q8(V))))
# 1285 probs vs scores storage
out(1285, probs_stored=dmg(run(probs8=lambda P: q8(P))), scores_stored=dmg(run(scores8=lambda S: q8(S))))
# 1286 denominator in FP8: position bias = error by query position tertile
O = run(denom8=True)
err_pos = [float(rel(O[:, :T // 3], REF[:, :T // 3])), float(rel(O[:, T // 3:2 * T // 3], REF[:, T // 3:2 * T // 3])),
           float(rel(O[:, 2 * T // 3:], REF[:, 2 * T // 3:]))]
out(1286, damage=dmg(O), err_by_query_tertile=err_pos)
# 1287 running max in BF16 (exact, this fixture) vs max of FP8 scores: emulate flash by
# quantising scores BEFORE max (error) vs after (reference path already exact-max)
def flash_variant(quant_before_max):
    outs = []
    for h in range(H):
        S = Q[h] @ K[h].T / math.sqrt(D) * temps[h]; S[:, 0] += 2.0
        if quant_before_max: S = q8(S)
        mx = S.max(axis=1, keepdims=True)
        E = np.exp(S - mx); P = E / E.sum(axis=1, keepdims=True)
        outs.append(P @ V[h])
    return np.stack(outs)
out(1287, max_from_fp8_scores=dmg(flash_variant(True)), max_exact=dmg(flash_variant(False)))
# 1288 rescale compounding across tiles: split keys into tiles, merge with FP8 rescale factors
def tiled(ntiles, q_rescale):
    outs = []
    for h in range(H):
        S = Q[h] @ K[h].T / math.sqrt(D) * temps[h]; S[:, 0] += 2.0
        m = np.full((T, 1), -1e30); l = np.zeros((T, 1)); acc = np.zeros((T, D))
        for t in range(ntiles):
            St = S[:, t * T // ntiles:(t + 1) * T // ntiles]
            mt = St.max(axis=1, keepdims=True)
            mn = np.maximum(m, mt)
            corr = np.exp(m - mn)
            if q_rescale: corr = q8(corr)
            Et = np.exp(St - mn)
            acc = acc * corr + Et @ V[h][t * T // ntiles:(t + 1) * T // ntiles]
            l = l * corr + Et.sum(axis=1, keepdims=True)
            m = mn
        outs.append(acc / np.maximum(l, 1e-300))
    return np.stack(outs)
res = {str(nt): dmg(tiled(nt, True)) for nt in (1, 4, 16, 64)}
res['exact_rescale_16'] = dmg(tiled(16, False))
out(1288, by_tiles=res)
# 1296 sink in BF16: V/K of token 0 kept exact
Kq, Vq = q8(K), q8(V); Kq[:, 0] = K[:, 0]; Vq[:, 0] = V[:, 0]
out(1296, sink_protected=dmg(run(Kq=Kq, Vq=Vq)), unprotected=dmg(run(Kq=q8(K), Vq=q8(V))),
    byte_cost_frac=2.0 / T)
# 1297 sink in FP8: attention mass on sink vs exact
def sink_mass(K_):
    S = np.stack([Q[h] @ K_[h].T / math.sqrt(D) * temps[h] for h in range(H)])
    S[:, :, 0] += 2.0
    P = np.exp(S - S.max(axis=2, keepdims=True)); P /= P.sum(axis=2, keepdims=True)
    return float(P[:, :, 0].mean())
out(1297, sink_mass_exact=sink_mass(K), sink_mass_fp8_keys=sink_mass(q8(K)))
# 1305 RoPE dimension fragility: error per dimension pair of rotated keys
def rope(x, pos):
    y = x.copy()
    for j in range(D // 2):
        th = pos / (10000 ** (2 * j / D))
        c, s = math.cos(th), math.sin(th)
        a, b = x[:, 2 * j].copy(), x[:, 2 * j + 1].copy()
        y[:, 2 * j] = a * c - b * s; y[:, 2 * j + 1] = a * s + b * c
    return y
Kr = np.stack([rope(K[0], i) for i in range(T)])
Kr_q = np.stack([rope(q8(K[0]), i) for i in range(T)])
per_pair = [float(rel(Kr_q[:, 2 * j:2 * j + 2], Kr[:, 2 * j:2 * j + 2])) for j in range(D // 2)]
out(1305, err_first_pair=per_pair[0], err_last_pair=per_pair[-1],
    err_by_pair=[round(float(x), 4) for x in per_pair[::8]],
    trend=float(np.polyfit(range(D // 2), per_pair, 1)[0]))
# 1309 temperature: token-choice flip rate at sampling temps (logits = final scores row)
lg = Sref_row = np.stack([Q[h] @ K[h].T / math.sqrt(D) * temps[h] for h in range(H)])[:, -1]
lgq = np.stack([q8(Q)[h] @ q8(K)[h].T / math.sqrt(D) * temps[h] for h in range(H)])[:, -1]
res = {}
for temp in (0.7, 1.0, 1.5):
    p = np.exp(lg / temp); p /= p.sum(axis=1, keepdims=True)
    pq = np.exp(lgq / temp); pq /= pq.sum(axis=1, keepdims=True)
    res[str(temp)] = {'argmax_flip': float((np.argmax(pq, axis=1) != np.argmax(p, axis=1)).mean()),
                      'tv_distance': float(0.5 * np.abs(pq - p).sum(axis=1).mean())}
out(1309, by_temp=res)
# 1310 softcapping: cap scores at tanh(x/c)*c before/after quantisation interaction
def capped(cap):
    def f(S):
        return np.tanh(S / cap) * cap
    return f
res = {}
for cap in (5.0, 20.0, 1e9):
    res[str(cap)] = dmg(run(scores8=lambda S: q8(capped(cap)(S))))
res['uncapped'] = dmg(run(scores8=lambda S: q8(S)))
out(1310, by_cap=res)
# 1311 additive distance bias survival
def with_bias(S):
    i = np.arange(T)[:, None]; j = np.arange(T)[None, :]
    return S - 0.01 * np.abs(i - j)
Sb = np.stack([with_bias(Q[h] @ K[h].T / math.sqrt(D) * temps[h]) for h in range(H)])
Sbq = q8(Sb)
bias_steps = float(np.abs(np.diff(np.sort(np.unique(np.round(Sb[0, 0] / (np.abs(Sb).max() / 448.0), 6)))))[:0].size)
out(1311, damage_with_bias=dmg(run(scores8=lambda S: q8(with_bias(S)))),
    damage_no_bias=dmg(run(scores8=lambda S: q8(S))),
    bias_step_vs_fp8_step={'bias_per_token': 0.01, 'fp8_step_at_score_scale': float(np.abs(Sb).max() / 448.0 * 0.0078)})
# 1312 entropy collapse vs context length
def entropy(P):
    return float(-(P * np.log(np.maximum(P, 1e-300))).sum(axis=2).mean())
res = {}
for Tc in (32, 128, 256):
    Pe = np.stack([np.exp((Q[h, :Tc] @ K[h, :Tc].T / math.sqrt(D) * temps[h])) for h in range(H)])
    Pe = Pe / Pe.sum(axis=2, keepdims=True)
    Sq = q8(np.log(np.maximum(Pe, 1e-300)))
    Eq = np.exp(Sq); Pq = Eq / Eq.sum(axis=2, keepdims=True)
    res[str(Tc)] = {'entropy_exact': entropy(Pe), 'entropy_fp8_probs': entropy(Pq)}
out(1312, by_context=res)
# 1313 head robustness ranking: solo damage per head
solo = []
for h in range(H):
    Qh, Kh, Vh = Q.copy(), K.copy(), V.copy()
    Qh[h] = q8(Q[h]); Kh[h] = q8(K[h]); Vh[h] = q8(V[h])
    solo.append(dmg(run(Qq=Qh, Kq=Kh, Vq=Vh)))
order = np.argsort(solo)
res = {}
for keep_bf16 in (0, 2, 4):
    Qh, Kh, Vh = q8(Q), q8(K), q8(V)
    for h in order[:keep_bf16]:
        Qh[h] = Q[h]; Kh[h] = K[h]; Vh[h] = V[h]
    res[f'protect_top{keep_bf16}'] = dmg(run(Qq=Qh, Kq=Kh, Vq=Vh))
out(1313, solo_damage=[round(float(x), 4) for x in solo], ranked=res)
# 1314 QK-norm: normalise Q,K rows to unit norm before scores
def normed(X):
    return X / np.maximum(np.linalg.norm(X, axis=2, keepdims=True), 1e-9)
res = {'unnormalised': dmg(run(Qq=q8(Q), Kq=q8(K), Vq=q8(V)))}
Qn, Kn = normed(Q), normed(K)
On = np.stack([attn(q8(Qn)[h:h + 1], q8(Kn)[h:h + 1], q8(V)[h:h + 1], temps[h])[0] for h in range(H)])
REFn = np.stack([attn(Qn[h:h + 1], Kn[h:h + 1], V[h:h + 1], temps[h])[0] for h in range(H)])
res['normalised'] = float(np.mean([rel(On[h], REFn[h]) for h in range(H)]))
out(1314, **res)
# 1315 clip outlier channels of K vs Q before quantisation
def clip_ch(X, pct=99.0):
    thr = np.percentile(np.abs(X), pct)
    return np.clip(X, -thr, thr)
out(1315, clip_K=dmg(run(Kq=q8(clip_ch(K)), Vq=q8(V))), clip_Q=dmg(run(Qq=q8(clip_ch(Q)), Vq=q8(V))),
    no_clip=dmg(run(Kq=q8(K), Vq=q8(V))))
# 1316 per-sequence scales vs static (domain shift simulated by per-head temp already;
# static = one scale for all heads fitted on head 0..3, per-seq = own scale)
def run_static():
    s = np.abs(K[:4]).max() / 448.0
    Kq = q8(K, E4M3FN_B, s)
    return dmg(run(Kq=Kq, Vq=q8(V)))
out(1316, per_sequence=dmg(run(Kq=q8(K), Vq=q8(V))), static_cross_domain=run_static())
# 1317 eviction scores from FP8 attention: top-k keep agreement
S_full = np.stack([Q[h] @ K[h].T / math.sqrt(D) * temps[h] for h in range(H)])
imp = S_full.mean(axis=1)
impq = q8(S_full).mean(axis=1)
keep_ref = np.argsort(-imp, axis=1)[:, :T // 2]; keep_q = np.argsort(-impq, axis=1)[:, :T // 2]
agree = float(np.mean([len(set(keep_ref[h]) & set(keep_q[h])) / (T // 2) for h in range(H)]))
out(1317, eviction_keep_agreement=agree)
print('PART1 DONE', flush=True)
