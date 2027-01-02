#!/usr/bin/env python3
"""Session 9 repair for ATTN #1369. v1's 'independent' caches were built by
permuting rows before per-row quantisation - but per-row quantisation is
permutation-equivariant, so the 'independent' realisations came out
bit-identical to the shared one. v2 draws genuinely independent
realisations: per-sample per-TENSOR scales fitted on different row subsets
(a different calibration draw per sample)."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B

CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/attn_std3.jsonl')
CK = open(CKP, 'a')
def q8r(x):
    a = np.abs(x).max(axis=1, keepdims=True)
    s = np.where(a == 0, 1.0, a / 448.0)
    flat = (x / s).reshape(-1)
    _, dq, kind = E4M3FN_B.quantize(flat)
    return np.where(kind == 0, dq, np.sign(flat) * 448.0).reshape(x.shape) * s
def q8t(x, s):
    flat = (x / s).reshape(-1)
    _, dq, kind = E4M3FN_B.quantize(flat)
    return (np.where(kind == 0, dq, np.sign(flat) * 448.0) * s).reshape(x.shape)
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)
def relerr(a, b): return float(np.sqrt((((a - b) ** 2).sum()) / max((b ** 2).sum(), 1e-300)))

rng2 = np.random.default_rng(1369)
S, L, DH = 8, 256, 64
K1 = rng2.standard_normal((L, DH)) * 0.9; K1[:, :3] *= 5.0
V1 = rng2.standard_normal((L, DH)) * 0.9
Qs = rng2.standard_normal((S, 1, DH)) * 0.9
def att1(q, K, V):
    return softmax(q @ K.T / math.sqrt(DH)) @ V
ref_outs = np.stack([att1(Qs[i], K1, V1) for i in range(S)])
Kq_shared, Vq_shared = q8r(K1), q8r(V1)
shared_outs = np.stack([att1(Qs[i], Kq_shared, Vq_shared) for i in range(S)])
indep_outs = []
for i in range(S):
    sub = rng2.integers(0, L, 64)   # per-sample calibration subset
    sK = np.abs(K1[sub]).max() / 448.0; sV = np.abs(V1[sub]).max() / 448.0
    indep_outs.append(att1(Qs[i], q8t(K1, sK), q8t(V1, sV)))
indep_outs = np.stack(indep_outs)
def pairdiv(outs):
    d = []
    for i in range(S):
        for j in range(i + 1, S):
            d.append(relerr(outs[i], outs[j]))
    return float(np.mean(d))
row = {'n': 1369, 'damage_shared_fp8': round(relerr(shared_outs, ref_outs), 4),
       'damage_indep_fp8': round(relerr(indep_outs, ref_outs), 4),
       'pairwise_div_bf16': round(pairdiv(ref_outs), 4),
       'pairwise_div_shared_fp8': round(pairdiv(shared_outs), 4),
       'pairwise_div_indep_fp8': round(pairdiv(indep_outs), 4),
       'note': 'v2 (v1 independent arm was permutation-identical to the shared arm - superseded): independent realisations via per-sample calibration-subset per-tensor scales'}
CK.write(json.dumps(row, default=float) + '\n'); CK.flush()
print('RESULT 1369 ' + json.dumps(row, default=float)[:330], flush=True)
print('ALL DONE', flush=True)
