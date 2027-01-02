#!/usr/bin/env python3
"""FP8-2000 session 8, ATTN fixture tranche part 2 (VM numpy): 1320, 1327, 1328,
1330-1333, 1335, 1336, 1342-1344, 1350, 1356-1360, 1363, 1371-1373."""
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
def q8_sr(x, f=E4M3FN_B):
    a = np.abs(x).max(); s = a / f.max_finite if a > 0 else 1.0
    v = f.vals; mag = np.abs(x / s)
    idx = np.clip(np.searchsorted(v, mag, side='left'), 1, len(v) - 1)
    lo, hi = v[idx - 1], v[idx]
    p = np.where(hi > lo, (mag - lo) / np.maximum(hi - lo, 1e-300), 0.0)
    return np.where(rng.random(x.shape) < p, hi, lo) * np.sign(x) * s
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
rng = np.random.default_rng(20240)
H, T, D = 8, 256, 64
temps = np.array([0.5, 0.8, 1.0, 1.5, 2.5, 4.0, 7.0, 12.0])
Q = rng.standard_normal((H, T, D)) * 0.6
K = rng.standard_normal((H, T, D)) * 0.6
K[:, :, :3] *= 6.0
V = rng.standard_normal((H, T, D))
V[:, :, :2] *= 5.0
def attn(Q_, K_, V_, temp):
    S = Q_ @ K_.transpose(0, 2, 1) / math.sqrt(D) * temp
    S[:, :, 0] += 2.0
    P = np.exp(S - S.max(axis=2, keepdims=True)); P /= P.sum(axis=2, keepdims=True)
    return P @ V_
REF = np.stack([attn(Q[h:h + 1], K[h:h + 1], V[h:h + 1], temps[h])[0] for h in range(H)])
def dmg(O): return float(np.mean([rel(O[h], REF[h]) for h in range(H)]))
def run(Qq=None, Kq=None, Vq=None):
    return np.stack([attn((Qq if Qq is not None else Q)[h:h + 1], (Kq if Kq is not None else K)[h:h + 1],
                          (Vq if Vq is not None else V)[h:h + 1], temps[h])[0] for h in range(H)])
# 1320 prefill vs decode: prefill damage = all queries; decode = last 32 queries only
Ofull = run(Kq=q8(K), Vq=q8(V))
out(1320, prefill_damage=dmg(Ofull),
    decode_damage=float(np.mean([rel(Ofull[h, -32:], REF[h, -32:]) for h in range(H)])))
# 1327 format by tensor: keys e5m2 vs e4m3, values e5m2 vs e4m3
res = {}
for kf, vf in (('e4m3', 'e4m3'), ('e5m2', 'e4m3'), ('e4m3', 'e5m2'), ('e5m2', 'e5m2')):
    F = {'e4m3': E4M3FN_B, 'e5m2': E5M2_B}
    res[f'K_{kf}_V_{vf}'] = dmg(run(Kq=q8(K, F[kf]), Vq=q8(V, F[vf])))
out(1327, **res)
# 1328 SR vs RNE on KV writes over long generation: simulate 64 sequential appends,
# each append requantises the cache (worst case) - drift of old entries
res = {}
for mode in ('rne', 'sr'):
    Kc = K.copy()
    drift = []
    base = K.copy()
    for step in range(64):
        Kc = q8(Kc) if mode == 'rne' else q8_sr(Kc)
        drift.append(float(rel(Kc, base)))
    res[mode] = {'final_drift': drift[-1], 'drift_at_8': drift[7]}
out(1328, **res)
# 1330 outlier key channels in BF16 alongside FP8 cache
Kq = q8(K); Kq[:, :, :3] = K[:, :, :3]
out(1330, outlier_channels_bf16=dmg(run(Kq=Kq, Vq=q8(V))), all_fp8=dmg(run(Kq=q8(K), Vq=q8(V))),
    byte_cost_frac=3.0 / D)
# 1331 rotation: Hadamard-like orthogonal spread (random orthogonal matrix)
Qo, _ = np.linalg.qr(rng.standard_normal((D, D)))
Kr = K @ Qo; Vr = V @ Qo
Or = np.stack([attn(Q[h:h + 1] @ Qo, q8(Kr)[h:h + 1], q8(Vr)[h:h + 1], temps[h])[0] for h in range(H)]) @ Qo.T
out(1331, rotated=dmg(Or), unrotated=dmg(run(Kq=q8(K), Vq=q8(V))))
# 1332 migration: scale Q down / K up by per-channel factors (move difficulty)
sj = np.abs(K).max(axis=(0, 1)) ** 0.5
Qm2 = Q / sj; Km2 = K * sj
Om = np.stack([attn(q8(Qm2)[h:h + 1], q8(Km2)[h:h + 1], q8(V)[h:h + 1], temps[h])[0] for h in range(H)])
out(1332, migrated=dmg(Om), baseline=dmg(run(Qq=q8(Q), Kq=q8(K), Vq=q8(V))))
# 1333 top-k set churn from FP8 scores
S = np.stack([Q[h] @ K[h].T / math.sqrt(D) * temps[h] for h in range(H)])
Sq = q8(S)
for k_ in (16,):
    agree = float(np.mean([len(set(np.argsort(-S[h, i])[:k_]) & set(np.argsort(-Sq[h, i])[:k_])) / k_
                           for h in range(H) for i in range(0, T, 16)]))
out(1333, top16_agreement=agree)
# 1335 padding contamination: append 25% padding keys with large values, masked out
pad = rng.standard_normal((H, T // 3, D)) * 8
Kpad = np.concatenate([K, pad], axis=1)
def run_masked(K_, V_):
    outs = []
    for h in range(H):
        S = Q[h] @ K_[h].T / math.sqrt(D) * temps[h]; S[:, 0] += 2.0
        S[:, T:] = -1e30
        P = np.exp(S - S.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        outs.append(P @ V_[h])
    return np.stack(outs)
Vpad = np.concatenate([V, rng.standard_normal((H, T // 3, D))], axis=1)
s_shared = np.abs(Kpad).max() / 448.0
O_shared = run_masked(q8(Kpad, E4M3FN_B, s_shared), Vpad)
O_masked = run_masked(q8(Kpad), Vpad)
out(1335, shared_scale_with_padding=dmg(O_shared), scale_masked=dmg(O_masked))
# 1336 requantise whole cache per append vs quantise once
Kc = K.copy(); once = q8(K)
for step in range(32): Kc = q8(Kc)
out(1336, quantise_once_damage=dmg(run(Kq=once, Vq=q8(V))),
    requantise_32x_damage=dmg(run(Kq=Kc, Vq=q8(V))))
# 1342 values: norm vs direction decomposition
O = run(Vq=q8(V))
norm_err = float(np.mean([abs(np.linalg.norm(O[h]) - np.linalg.norm(REF[h])) / np.linalg.norm(REF[h]) for h in range(H)]))
dir_err = float(np.mean([1 - np.sum(O[h] * REF[h]) / (np.linalg.norm(O[h]) * np.linalg.norm(REF[h])) for h in range(H)]))
out(1342, norm_rel_err=norm_err, direction_err_1m_cos=dir_err, total=dmg(O))
# 1343 queries: ranking vs global rescale
Sq = np.stack([q8(Q)[h] @ K[h].T / math.sqrt(D) * temps[h] for h in range(H)])
top_match = float(np.mean([len(set(np.argsort(-S[h, i])[:8]) & set(np.argsort(-Sq[h, i])[:8])) / 8
                           for h in range(H) for i in range(0, T, 32)]))
scale_ratio = float(np.median(np.abs(Sq) / np.maximum(np.abs(S), 1e-9)))
out(1343, top8_match=top_match, median_score_scale_ratio=scale_ratio, damage=dmg(run(Qq=q8(Q))))
# 1344 map survival: overlap + rank correlation of attention maps
P_ref = np.stack([np.exp((Q[h] @ K[h].T / math.sqrt(D) * temps[h])) for h in range(H)])
P_ref = P_ref / P_ref.sum(axis=2, keepdims=True)
Sq2 = np.stack([q8(Q)[h] @ q8(K)[h].T / math.sqrt(D) * temps[h] for h in range(H)])
P_q = np.exp(Sq2 - Sq2.max(axis=2, keepdims=True)); P_q /= P_q.sum(axis=2, keepdims=True)
ov = float(np.mean([np.minimum(P_ref[h], P_q[h]).sum() / 256 for h in range(H)]))
from scipy.stats import spearmanr
rc = float(np.mean([spearmanr(P_ref[h, i], P_q[h, i]).statistic for h in range(H) for i in range(0, T, 64)]))
out(1344, map_overlap=ov, rank_corr=rc)
# 1350 reload double quantisation (idempotence check on cache entries)
out(1350, single=dmg(run(Kq=q8(K), Vq=q8(V))), double=dmg(run(Kq=q8(q8(K)), Vq=q8(q8(V)))))
# 1356 first layers: emulate layer index by re-tempering (layers 0/1 = low temp positional)
solo = {}
for h in (0, 1):
    solo[f'head{h}_temp{temps[h]}'] = dmg(run(Kq=np.stack([q8(K[j]) if j == h else K[j] for j in range(H)]),
                                              Vq=np.stack([q8(V[j]) if j == h else V[j] for j in range(H)])))
out(1356, **solo, note='heads 0/1 carry the lowest temperatures (positional/sink-like) in this fixture')
# 1357 damage vs head entropy
ent = []
for h in range(H):
    P = np.exp(Q[h] @ K[h].T / math.sqrt(D) * temps[h]); P /= P.sum(axis=1, keepdims=True)
    ent.append(float(-(P * np.log(np.maximum(P, 1e-300))).sum(axis=1).mean()))
solo_h = []
for h in range(H):
    Oh = run(Kq=np.stack([q8(K[j]) if j == h else K[j] for j in range(H)]),
             Vq=np.stack([q8(V[j]) if j == h else V[j] for j in range(H)]))
    solo_h.append(float(rel(Oh[h], REF[h])))
out(1357, entropy=[round(float(x), 2) for x in ent], solo_damage=[round(float(x), 4) for x in solo_h],
    corr=float(np.corrcoef(ent, solo_h)[0, 1]))
# 1358 per-head vs per-layer scales on scores
def run_headscale(mode):
    outs = []
    for h in range(H):
        S = Q[h] @ K[h].T / math.sqrt(D) * temps[h]
        if mode == 'head': Sq = q8(S)
        else:
            s = np.abs(np.stack([Q[j] @ K[j].T for j in range(H)])).max() / 448.0
            Sq = q8(S, E4M3FN_B, s)
        P = np.exp(Sq - Sq.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        outs.append(P @ V[h])
    return np.stack(outs)
out(1358, per_head=dmg(run_headscale('head')), per_layer=dmg(run_headscale('layer')))
# 1359 effective temperature shift per head
res = {}
for h in range(H):
    S = Q[h] @ K[h].T / math.sqrt(D) * temps[h]
    Sq = q8(Q)[h] @ q8(K)[h].T / math.sqrt(D) * temps[h]
    P = np.exp(S - S.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
    Pq = np.exp(Sq - Sq.max(axis=1, keepdims=True)); Pq /= Pq.sum(axis=1, keepdims=True)
    e = float(-(P * np.log(np.maximum(P, 1e-300))).sum(axis=1).mean())
    eq = float(-(Pq * np.log(np.maximum(Pq, 1e-300))).sum(axis=1).mean())
    res[f'h{h}'] = {'entropy_exact': round(e, 3), 'entropy_fp8': round(eq, 3)}
out(1359, by_head=res)
# 1360 Q and cache both FP8: interaction through the dot product
dQ = dmg(run(Qq=q8(Q))); dKV = dmg(run(Kq=q8(K), Vq=q8(V))); dAll = dmg(run(Qq=q8(Q), Kq=q8(K), Vq=q8(V)))
out(1360, solo_Q=dQ, solo_KV=dKV, both=dAll, additive=dQ + dKV,
    multiplicative=float(math.sqrt(dQ ** 2 + dKV ** 2)))
# 1363 asymmetric KV at equal bytes (this fixture: K has outlier channels, V plain-ish)
out(1363, keys_fp8_values_bf16=dmg(run(Kq=q8(K))), keys_bf16_values_fp8=dmg(run(Vq=q8(V))),
    both_fp8=dmg(run(Kq=q8(K), Vq=q8(V))))
# 1371 output-side FP8 vs score-side FP8
Oproj = rng.standard_normal((D, D)) * 0.3
def with_proj(O_):
    return O_ @ Oproj
REFp = with_proj(REF)
d_in = float(np.mean([rel(with_proj(run(Kq=q8(K), Vq=q8(V))[h]), REFp[h]) for h in range(H)]))
d_out = float(np.mean([rel(q8(with_proj(REF)[h]), REFp[h]) for h in range(H)]))
out(1371, inside_score_damage=d_in, output_side_damage=d_out)
# 1372 one bad head: head with outlier V channels quantised alone vs all
solo = {}
for h in range(H):
    Vq = V.copy(); Vq[h] = q8(V[h])
    solo[f'h{h}'] = float(rel(run(Vq=Vq)[h], REF[h]))
out(1372, solo_head_damage={k: round(v, 4) for k, v in solo.items()},
    all_heads=dmg(run(Vq=q8(V))))
# 1373 dominant head share
norms = [float(np.linalg.norm(REF[h])) for h in range(H)]
dom = int(np.argmax(norms))
Vq = V.copy(); Vq[dom] = q8(V[dom])
out(1373, head_norms=[round(n, 2) for n in norms], dominant_head=dom,
    dominant_solo_damage=float(rel(run(Vq=Vq)[dom], REF[dom])),
    dominant_share_of_total=float(norms[dom] ** 2 / sum(n ** 2 for n in norms)))
print('PART2 DONE', flush=True)
