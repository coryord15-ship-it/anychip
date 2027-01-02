#!/usr/bin/env python3
"""FP8-2000 session 8, SPARSE synthetic tranche (VM numpy). Clamped metric.
Errors vs the dense FP64 reference unless a cell says otherwise."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B
DONE = set()
if os.path.exists(os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/sparse_vm1.jsonl')):
    for line in open(os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/sparse_vm1.jsonl')):
        DONE.add(json.loads(line)['n'])
CK = open(os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/sparse_vm1.jsonl'), 'a')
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
rng = np.random.default_rng(31337)
M, K, N = 256, 512, 256
A0 = rng.standard_normal((M, K)) * 0.7
B0 = rng.standard_normal((K, N)) * 0.5
F = {'e4m3': E4M3FN_B, 'e5m2': E5M2_B}
BASE = {nm: gerr(A0, B0, f) for nm, f in F.items()}
def rand_mask(shape, rate, rng):
    return rng.random(shape) >= rate
def mag_mask(X, rate):
    thr = np.percentile(np.abs(X), rate * 100) if rate > 0 else -np.inf
    return np.abs(X) >= thr
# 951 weight sparsity (random, matched nonzero distribution: renormalise survivors to same RMS)
res = {}
for rate in (0.0, 0.3, 0.5, 0.7, 0.9):
    m = rand_mask(B0.shape, rate, rng)
    Bs = B0 * m
    if rate > 0: Bs = Bs * (np.linalg.norm(B0) / np.linalg.norm(Bs))
    res[str(rate)] = {nm: gerr(A0, Bs, f) for nm, f in F.items()}
out(951, by_rate=res, dense=BASE)
# 952 activation sparsity
res = {}
for rate in (0.0, 0.3, 0.5, 0.7, 0.9):
    m = rand_mask(A0.shape, rate, rng)
    As = A0 * m
    if rate > 0: As = As * (np.linalg.norm(A0) / np.linalg.norm(As))
    res[str(rate)] = {nm: gerr(As, B0, f) for nm, f in F.items()}
out(952, by_rate=res, dense=BASE)
# 953 overlap pattern along the K axis (both operands 50% sparse in K):
# A keeps K-set S per row-pattern, B keeps K-set T; overlap = |S and T|.
kpat = rng.random(K) >= 0.5
res = {}
for mode in ('aligned', 'random', 'anti'):
    if mode == 'aligned': kB = kpat.copy()
    elif mode == 'anti': kB = ~kpat
    else: kB = rng.random(K) >= 0.5
    res[mode] = {nm: gerr(A0 * kpat[None, :], B0 * kB[:, None], f) for nm, f in F.items()}
out(953, by_overlap=res)
# 954 sparse A vs sparse B at 50%
out(954, sparse_act={nm: gerr(A0 * rand_mask(A0.shape, 0.5, rng), B0, f) for nm, f in F.items()},
    sparse_weight={nm: gerr(A0, B0 * rand_mask(B0.shape, 0.5, rng), f) for nm, f in F.items()}, dense=BASE)
# 958 N:M patterns at 50%: 2:4, 2:8, 4:8 (keep largest in group), vs unstructured 50%
def nm_mask(X, n_, m_):
    Xg = X.reshape(X.shape[0], -1, m_)
    idx = np.argsort(-np.abs(Xg), axis=2)
    keep = np.zeros_like(Xg, dtype=bool)
    np.put_along_axis(keep, idx[:, :, :n_], True, axis=2)
    return keep.reshape(X.shape)
res = {}
for nm_name, mk in (('2:4', lambda X: nm_mask(X, 2, 4)), ('2:8', lambda X: nm_mask(X, 2, 8)),
                    ('4:8', lambda X: nm_mask(X, 4, 8)), ('unstructured', lambda X: rand_mask(X.shape, 0.5, rng))):
    res[nm_name] = {nm: gerr(A0, B0 * mk(B0), f) for nm, f in F.items()}
out(958, by_pattern=res, dense=BASE)
# 959 block sparsity vs unstructured (rate 0.5)
res = {}
for bs in (1, 4, 16, 64, 256):
    nb = K // bs
    blocks = rng.random((M, nb)) >= 0.5
    m = np.repeat(blocks, bs, axis=1)
    res[str(bs)] = {nm: gerr(A0 * m, B0, f) for nm, f in F.items()}
out(959, by_block=res)
# 960 per-block scales rescue block-sparse (bs=64, rate sweep)
def gerr_block(A, B, f, bs):
    Aq = np.empty_like(A)
    for i in range(0, A.shape[1], bs):
        blk = A[:, i:i + bs]; s = np.abs(blk).max() / f.max_finite if np.abs(blk).max() > 0 else 1.0
        Aq[:, i:i + bs], _ = q(blk, f, s)
    Bq, _ = q(B, f); return rel(Aq @ Bq, A @ B)
res = {}
for rate in (0.5, 0.75, 0.9):
    nb = K // 64
    blocks = rng.random((M, nb)) >= rate
    As = A0 * np.repeat(blocks, 64, axis=1)
    res[str(rate)] = {'tensor': {nm: gerr(As, B0, f) for nm, f in F.items()},
                      'block64': {nm: gerr_block(As, B0, f, 64) for nm, f in F.items()}}
out(960, by_rate=res)
# 961 row vs column pruning (50%)
mr = rand_mask((M, 1), 0.5, rng) * np.ones((1, K))
mc = np.ones((M, 1)) * rand_mask((1, K), 0.5, rng)
out(961, rows={nm: gerr(A0 * mr, B0, f) for nm, f in F.items()},
    cols={nm: gerr(A0 * mc, B0, f) for nm, f in F.items()}, dense=BASE)
# 962 prune outlier channels (largest-amax K channels) vs random channels, 12.5%
amax_ch = np.abs(A0).max(axis=0); order = np.argsort(-amax_ch)
res = {}
for mode in ('outlier', 'random'):
    keep = np.ones(K, dtype=bool)
    drop = order[:K // 8] if mode == 'outlier' else rng.choice(K, K // 8, replace=False)
    keep[drop] = False
    res[mode] = {nm: gerr(A0[:, keep], B0[keep], f) for nm, f in F.items()}
out(962, pruned=res, dense=BASE)
# 966 MoE token dropping: frozen vs refit scales on survivors
res = {}
for drop in (0.1, 0.3, 0.5, 0.7):
    keep = rand_mask((M,), drop, rng)
    As = A0[keep]
    _, s_frozen = q(A0, E4M3FN_B)
    res[str(drop)] = {}
    for nm, f in F.items():
        _, sf = q(A0, f)
        Aq_fr, _ = q(As, f, sf); Aq_rf, _ = q(As, f)
        Bq, _ = q(B0, f)
        res[str(drop)][nm] = {'frozen': rel(Aq_fr @ Bq, As @ B0), 'refit': rel(Aq_rf @ Bq, As @ B0)}
out(966, by_drop=res)
# 968 prune largest weights (amax falls) vs prune random at same rate
res = {}
for rate in (0.1, 0.3, 0.5):
    thr = np.percentile(np.abs(B0), (1 - rate) * 100)
    Bp = np.where(np.abs(B0) >= thr, 0.0, B0)   # remove the largest `rate`
    Br = B0 * rand_mask(B0.shape, rate, rng)
    res[str(rate)] = {'prune_largest': {nm: gerr(A0, Bp, f) for nm, f in F.items()},
                      'prune_random': {nm: gerr(A0, Br, f) for nm, f in F.items()},
                      'amax_after': float(np.abs(Bp).max()), 'amax_before': float(np.abs(B0).max())}
out(968, by_rate=res, dense=BASE)
# 969 prune smallest weights only
res = {}
for rate in (0.1, 0.3, 0.5):
    thr = np.percentile(np.abs(B0), rate * 100)
    Bp = np.where(np.abs(B0) < thr, 0.0, B0)
    res[str(rate)] = {nm: gerr(A0, Bp, f) for nm, f in F.items()}
    res[str(rate)]['amax_after'] = float(np.abs(Bp).max())
out(969, by_rate=res, dense=BASE, amax_before=float(np.abs(B0).max()))
# 970 magnitude vs random pruning, FP8 vs FP16 (bf16-emulated via fp8ref-style cast: use float16)
def gerr_f16(A, B):
    return rel(A.astype(np.float16).astype(np.float64) @ B.astype(np.float16).astype(np.float64), A @ B)
res = {}
for rate in (0.3, 0.5, 0.7):
    Bm = B0 * mag_mask(B0, rate); Br = B0 * rand_mask(B0.shape, rate, rng)
    res[str(rate)] = {'fp8_mag': gerr(A0, Bm, E4M3FN_B), 'fp8_rand': gerr(A0, Br, E4M3FN_B),
                      'fp16_mag': gerr_f16(A0, Bm), 'fp16_rand': gerr_f16(A0, Br)}
out(970, by_rate=res)
# 971 gradient top-k direction error
G = rng.standard_normal((M, K)) * np.exp(rng.standard_normal((M, K)))  # heavy-tailed grads
res = {}
for keep in (0.5, 0.1, 0.01):
    thr = np.percentile(np.abs(G), (1 - keep) * 100)
    Gk = np.where(np.abs(G) >= thr, G, 0.0)
    Gq8, _ = q(Gk, E4M3FN_B)
    cos8 = float((Gq8 * G).sum() / (np.linalg.norm(Gq8) * np.linalg.norm(G)))
    G16 = Gk.astype(np.float16).astype(np.float64)
    cos16 = float((G16 * G).sum() / (np.linalg.norm(G16) * np.linalg.norm(G)))
    res[str(keep)] = {'fp8_cos': cos8, 'fp16_cos': cos16, 'fp8_dir_err': 1 - cos8, 'fp16_dir_err': 1 - cos16}
out(971, by_keep=res)
print('PART1 DONE', flush=True)
