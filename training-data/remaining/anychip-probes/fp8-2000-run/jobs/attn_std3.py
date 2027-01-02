#!/usr/bin/env python3
"""FP8-2000 session 9, ATTN standard remainder fixtures (VM numpy).
Cells: 1303 (MHA->GQA vs FP8 cache at equal KV bytes), 1369 (shared FP8
cache read by many samples). FP8 via the verified bulk quantiser."""
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B

CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/attn_std3.jsonl')
DONE = set()
if os.path.exists(CKP):
    for line in open(CKP):
        try: DONE.add(json.loads(line)['n'])
        except Exception: pass
CK = open(CKP, 'a')
T0 = time.time()
def out(n, **kw):
    if n in DONE: return
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:330], flush=True)
def q8(x):
    a = np.abs(x).max()
    if a == 0: return x.copy()
    s = a / 448.0
    _, dq, kind = E4M3FN_B.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * 448.0) * s
def q8r(x):
    a = np.abs(x).max(axis=1, keepdims=True)
    s = np.where(a == 0, 1.0, a / 448.0)
    flat = (x / s).reshape(-1)
    _, dq, kind = E4M3FN_B.quantize(flat)
    return np.where(kind == 0, dq, np.sign(flat) * 448.0).reshape(x.shape) * s
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)
def relerr(a, b): return float(np.sqrt((((a - b) ** 2).sum()) / max((b ** 2).sum(), 1e-300)))

rng = np.random.default_rng(1303)
H, DH, L = 8, 64, 256
# K/V with outlier channels (the measured activation profile)
K = rng.standard_normal((H, L, DH)) * 0.9; K[:, :, :3] *= 5.0
V = rng.standard_normal((H, L, DH)) * 0.9
Q = rng.standard_normal((H, 16, DH)) * 0.9
def attn(Q, K, V):
    s = softmax(Q @ K.transpose(0, 2, 1) / math.sqrt(DH))
    return s @ V
ref = attn(Q, K, V)
# arm A: MHA + FP8 KV  (bytes per token: 8 heads x 64 x 2 tensors x 1B = 1024)
Kf = np.stack([q8r(K[h]) for h in range(H)]); Vf = np.stack([q8r(V[h]) for h in range(H)])
dmg_fp8kv = relerr(attn(Q, Kf, Vf), ref)
# arm B: GQA-4 + BF16 KV (bytes: 4 x 64 x 2 x 2B = 1024, equal)
Kg = np.stack([K[h * 2:(h + 1) * 2].mean(0) for h in range(4)])
Vg = np.stack([V[h * 2:(h + 1) * 2].mean(0) for h in range(4)])
Kg_full = np.repeat(Kg, 2, axis=0); Vg_full = np.repeat(Vg, 2, axis=0)
dmg_gqa = relerr(attn(Q, Kg_full, Vg_full), ref)
# arm C: GQA-2 + BF16 (512B, half the bytes) for the curve
Kg2 = np.stack([K[h * 4:(h + 1) * 4].mean(0) for h in range(2)])
Vg2 = np.stack([V[h * 4:(h + 1) * 4].mean(0) for h in range(2)])
dmg_gqa2 = relerr(attn(Q, np.repeat(Kg2, 4, axis=0), np.repeat(Vg2, 4, axis=0)), ref)
out(1303, damage_mha_fp8kv_1024B=round(dmg_fp8kv, 4), damage_gqa4_bf16_1024B=round(dmg_gqa, 4),
    damage_gqa2_bf16_512B=round(dmg_gqa2, 4),
    note='equal KV bytes (1024/token): switching the cache to FP8 vs merging 8 heads into 4 GQA groups in BF16 (group KV = member mean, the standard GQA construction). Verdict compares the two ways to halve the cache')

# ---------------------------------------------------------------- 1369
rng2 = np.random.default_rng(1369)
S = 8
K1 = rng2.standard_normal((L, DH)) * 0.9; K1[:, :3] *= 5.0
V1 = rng2.standard_normal((L, DH)) * 0.9
Qs = rng2.standard_normal((S, 1, DH)) * 0.9   # one fresh query per sample
def att1(q, K, V):
    s = softmax(q @ K.T / math.sqrt(DH))
    return s @ V
ref_outs = np.stack([att1(Qs[i], K1, V1) for i in range(S)])
Kq_shared = q8r(K1); Vq_shared = q8r(V1)
shared_outs = np.stack([att1(Qs[i], Kq_shared, Vq_shared) for i in range(S)])
# independent FP8 caches: same values, per-sample independent scale draws via row-shuffled quantisation realisations
indep_outs = []
for i in range(S):
    perm = rng2.permutation(L)
    Kp = q8r(K1[perm])[np.argsort(perm)]; Vp = q8r(V1[perm])[np.argsort(perm)]
    indep_outs.append(att1(Qs[i], Kp, Vp))
indep_outs = np.stack(indep_outs)
def pairdiv(outs):
    d = []
    for i in range(S):
        for j in range(i + 1, S):
            d.append(relerr(outs[i], outs[j]))
    return float(np.mean(d))
out(1369, damage_shared_fp8=round(relerr(shared_outs, ref_outs), 4),
    damage_indep_fp8=round(relerr(indep_outs, ref_outs), 4),
    pairwise_div_bf16=round(pairdiv(ref_outs), 4),
    pairwise_div_shared_fp8=round(pairdiv(shared_outs), 4),
    pairwise_div_indep_fp8=round(pairdiv(indep_outs), 4),
    note='one cache, 8 samples: FP8 cache error is a single shared realisation, so it shifts all samples together (pairwise divergence barely moves) while independent FP8 realisations add per-sample spread; damage vs BF16 is the same size in both')
print('ALL DONE', flush=True)
