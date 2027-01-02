#!/usr/bin/env python3
"""FP8-2000 session 8, SPARSE part 2 (VM numpy): attention/KV sims + statistics cells."""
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
rng = np.random.default_rng(777)
F = {'e4m3': E4M3FN_B, 'e5m2': E5M2_B}
# attention fixture: T=128 tokens, d=64; scores with causal structure
T, D = 128, 64
Qm = rng.standard_normal((T, D)) * 0.5; Km = rng.standard_normal((T, D)) * 0.5
Vm = rng.standard_normal((T, D)); Vm[:, :4] *= 8   # outlier channels in V (STATE record)
S = Qm @ Km.T / math.sqrt(D)
P = np.exp(S - S.max(axis=1, keepdims=True)); P = P / P.sum(axis=1, keepdims=True)
Oref = P @ Vm
def attn_err(Pu, Vu, f, mask=None):
    Pq, _ = q(Pu, f); Vq, _ = q(Vu, f)
    O = Pq @ Vq
    ref = Pu @ Vu
    if mask is not None:
        return rel(O[mask], ref[mask])
    return rel(O, ref)
causal = np.tril(np.ones((T, T), dtype=bool))
# 963 causal vs full (surviving entries)
res = {}
for nm, f in F.items():
    full = attn_err(P, Vm, f)
    Pq, _ = q(np.where(causal, P, 0.0), f); Vq, _ = q(Vm, f)
    surv = rel((Pq @ Vq)[causal.any(axis=1)], (np.where(causal, P, 0.0) @ Vm)[causal.any(axis=1)])
    res[nm] = {'full': full, 'causal_surviving': surv}
out(963, **res)
# 964 sliding window vs global
res = {}
for w in (8, 32, 128):
    win = np.array([[1.0 if 0 <= i - j < w else 0.0 for j in range(T)] for i in range(T)])
    Pw = P * win; Pw = Pw / np.maximum(Pw.sum(axis=1, keepdims=True), 1e-300)
    res[str(w)] = {nm: attn_err(Pw, Vm, f) for nm, f in F.items()}
out(964, by_window=res)
# 965 top-k attention: dropped tail vs rounding of kept
res = {}
for k_ in (4, 16, 64):
    idx = np.argsort(-P, axis=1)[:, :k_]
    Pk = np.zeros_like(P); np.put_along_axis(Pk, idx, np.take_along_axis(P, idx, axis=1), axis=1)
    row = {}
    for nm, f in F.items():
        Pq, _ = q(Pk, f); Vq, _ = q(Vm, f)
        total = rel(Pq @ Vq, Oref)
        round_only = rel(Pq @ Vm, Pk @ Vm)   # rounding of kept, exact V, vs sparse-exact
        tail_only = rel(Pk @ Vm, Oref)       # dropped tail alone
        row[nm] = {'total': total, 'rounding_of_kept': round_only, 'dropped_tail': tail_only}
    res[str(k_)] = row
out(965, by_k=res)
# 973 KV eviction split: evict 50% by recency; survivors FP8
res = {}
for nm, f in F.items():
    keep = np.zeros(T, dtype=bool); keep[T // 2:] = True
    Pe, Ve = P[:, keep], Vm[keep]
    Pe = Pe / Pe.sum(axis=1, keepdims=True)
    evict_only = rel(Pe @ Ve, Oref)
    Pq, _ = q(Pe, f); Vq, _ = q(Ve, f)
    both = rel(Pq @ Vq, Oref)
    fp8_only = attn_err(P, Vm, f)
    res[nm] = {'eviction_only': evict_only, 'eviction_plus_fp8': both, 'fp8_only': fp8_only}
out(973, **res)
# 974 importance vs recency eviction (keep 50%)
imp = P.sum(axis=0)
res = {}
for rule in ('recency', 'importance'):
    keep = np.zeros(T, dtype=bool)
    if rule == 'recency': keep[T // 2:] = True
    else: keep[np.argsort(-imp)[:T // 2]] = True
    Pe, Ve = P[:, keep], Vm[keep]; Pe = Pe / Pe.sum(axis=1, keepdims=True)
    row = {}
    for nm, f in F.items():
        Pq, _ = q(Pe, f); Vq, _ = q(Ve, f)
        row[nm] = rel(Pq @ Vq, Oref)
    res[rule] = row
out(974, **res)
# 976 per-survivor error concentration
A = rng.standard_normal((256, 512)) * 0.7; B = rng.standard_normal((512, 256)) * 0.5
res = {}
for rate in (0.0, 0.5, 0.9):
    m = rng.random(B.shape) >= rate
    Bs = B * m
    Bq, _ = q(Bs, E4M3FN_B)
    surv = m & (B != 0)
    per_surv = float(np.sqrt((((Bq - Bs) ** 2)[surv]).mean()) / np.sqrt((Bs[surv] ** 2).mean())) if surv.any() else 0.0
    res[str(rate)] = {'total_err': gerr(A, Bs, E4M3FN_B), 'per_survivor_rel': per_surv}
out(976, by_rate=res)
# 977 survivor magnitude shift after magnitude pruning
res = {}
for rate in (0.3, 0.5, 0.7, 0.9):
    thr = np.percentile(np.abs(B), rate * 100)
    Bs = np.where(np.abs(B) >= thr, B, 0.0)
    surv = Bs[Bs != 0]
    res[str(rate)] = {'survivor_rms_ratio': float(np.sqrt((surv ** 2).mean()) / np.sqrt((B ** 2).mean())),
                      'err': gerr(A, Bs, E4M3FN_B)}
out(977, by_rate=res, dense_err=gerr(A, B, E4M3FN_B))
# 981 per-token dynamic sparsity vs average-fitted scales
res = {}
At = rng.standard_normal((256, 512)) * 0.7
rates = np.concatenate([np.zeros(128), np.full(128, 0.9)])  # half dense tokens, half 90% sparse
mask = rng.random(At.shape) >= rates[:, None]
As = At * mask
_, s_avg = q(As, E4M3FN_B)
Aq_avg, _ = q(As, E4M3FN_B, s_avg)
Aq_row = np.empty_like(As)
for i in range(256): Aq_row[i], _ = q(As[i], E4M3FN_B)
Bq, _ = q(B, E4M3FN_B)
res = {'avg_scale_err': rel(Aq_avg @ Bq, As @ B), 'row_scale_err': rel(Aq_row @ Bq, As @ B)}
out(981, **res)
# 982 static x dynamic compound: additive vs multiplicative
e_w = gerr(A, B * (rng.random(B.shape) >= 0.5), E4M3FN_B)
e_a = gerr(A * (rng.random(A.shape) >= 0.5), B, E4M3FN_B)
mA = rng.random(A.shape) >= 0.5; mB = rng.random(B.shape) >= 0.5
e_both = gerr(A * mA, B * mB, E4M3FN_B)
e_dense = gerr(A, B, E4M3FN_B)
out(982, dense=e_dense, weight_only=e_w, act_only=e_a, both=e_both,
    additive_pred=float(e_dense + (e_w - e_dense) + (e_a - e_dense)),
    multiplicative_pred=float(e_dense * (e_w / e_dense) * (e_a / e_dense)))
# 983 hybrid: outlier channels dense, rest sparse (same nnz as uniform 50%)
res = {}
out_ch = np.abs(A).max(axis=0) > np.percentile(np.abs(A).max(axis=0), 90)
m_uni = rng.random(A.shape) >= 0.5
m_hyb = np.ones_like(A, dtype=bool); m_hyb[:, ~out_ch] = rng.random((A.shape[0], int((~out_ch).sum()))) >= 0.444
res = {'uniform': gerr(A * m_uni, B, E4M3FN_B), 'hybrid': gerr(A * m_hyb, B, E4M3FN_B),
       'nnz_uni': int(m_uni.sum()), 'nnz_hyb': int(m_hyb.sum())}
out(983, **res)
# 984 sparsity only in outlier channels
res = {}
for rate in (0.3, 0.5, 0.7, 0.9):
    m = np.ones_like(A, dtype=bool); m[:, out_ch] = rng.random((A.shape[0], int(out_ch.sum()))) >= rate
    res[str(rate)] = gerr(A * m, B, E4M3FN_B)
out(984, by_rate=res, dense=gerr(A, B, E4M3FN_B))
# 985 misalignment: sparsity blocks vs scale groups offset by half block
def block_mask(shape, bs, rate, offset):
    nb = shape[1] // bs
    keep = rng.random((shape[0], nb)) >= rate
    m = np.repeat(keep, bs, axis=1)
    return np.roll(m, offset, axis=1)
res = {}
for off in (0, 16):
    m = block_mask(A.shape, 32, 0.5, off)
    As = A * m
    Aq = np.empty_like(As)
    for i in range(0, 512, 32):
        Aq[:, i:i + 32], _ = q(As[:, i:i + 32], E4M3FN_B)
    Bq, _ = q(B, E4M3FN_B)
    res[str(off)] = rel(Aq @ Bq, As @ B)
out(985, by_offset=res)
# 986 clustered vs dispersed nonzeros within scale groups
res = {}
for mode in ('clustered', 'dispersed'):
    m = np.zeros((256, 512), dtype=bool)
    for i in range(256):
        for g0 in range(0, 512, 32):
            if mode == 'clustered': m[i, g0:g0 + 16] = True
            else: m[i, g0:g0 + 32:2] = True
    res[mode] = gerr(A * m, B, E4M3FN_B)
out(986, **res)
# 987 Q/K/V operand sensitivity (sparsify each alone, 50%)
res = {}
for op in ('Q', 'K', 'V'):
    Qs, Ks, Vs = Qm.copy(), Km.copy(), Vm.copy()
    if op == 'Q': Qs = Qs * (rng.random(Qs.shape) >= 0.5)
    if op == 'K': Ks = Ks * (rng.random(Ks.shape) >= 0.5)
    if op == 'V': Vs = Vs * (rng.random(Vs.shape) >= 0.5)
    Sx = Qs @ Ks.T / math.sqrt(D)
    Px = np.exp(Sx - Sx.max(axis=1, keepdims=True)); Px /= Px.sum(axis=1, keepdims=True)
    Pq, _ = q(Px, E4M3FN_B); Vq, _ = q(Vs, E4M3FN_B)
    res[op] = rel(Pq @ Vq, Oref)
out(987, by_operand=res, dense=attn_err(P, Vm, E4M3FN_B))
# 988 near-zero softmax outputs thresholded
res = {}
for thr in (0.0, 1e-4, 1e-3, 1e-2):
    Pt = np.where(P >= thr, P, 0.0)
    res[str(thr)] = {nm: attn_err(Pt, Vm, f) for nm, f in F.items()}
out(988, by_threshold=res)
print('PART2 DONE', flush=True)
