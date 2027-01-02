#!/usr/bin/env python3
"""FP8-2000 session 8, MODEL fixtures (VM numpy): 1442, 1444, 1445, 1466, 1481."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B
def q8(x, s=None):
    if s is None:
        a = np.abs(x).max(); s = a / 448.0 if a > 0 else 1.0
    _, dq, kind = E4M3FN_B.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * 448.0) * s
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
rng = np.random.default_rng(3031)
Dd = 256
# 1442 early vs late damage propagation through a 24-block residual chain
blocks = [rng.standard_normal((Dd, Dd)) * 0.06 for _ in range(24)]
def run_chain(dmg_layer):
    h = rng.standard_normal((256, Dd))
    ref = h.copy()
    for li, Wm in enumerate(blocks):
        ref = ref + (ref @ Wm.T) * 0.5
        h = h + (h @ (q8(Wm) if li == dmg_layer else Wm).T) * 0.5
    return float(rel(h, ref))
out1442 = {'layer0': run_chain(0), 'layer12': run_chain(12), 'layer23': run_chain(23)}
print('RESULT 1442', json.dumps(out1442), flush=True)
# 1444 head: top vs tail damage
V_, NT = 4000, 512
logits = rng.standard_normal((NT, V_)) * 2.0
lq = q8(logits)
top_same = float((lq.argmax(axis=1) == logits.argmax(axis=1)).mean())
def softmax(z):
    z = z - z.max(axis=1, keepdims=True); e = np.exp(z); return e / e.sum(axis=1, keepdims=True)
P, Pq = softmax(logits), softmax(lq)
tail_kl = float((P * np.log(np.maximum(P, 1e-12) / np.maximum(Pq, 1e-12))).sum(axis=1).mean())
top_prob_shift = float(np.abs(P.max(axis=1) - Pq.max(axis=1)).mean())
print('RESULT 1444', json.dumps({'top1_agreement': top_same, 'mean_kl_full': tail_kl, 'top_prob_abs_shift': top_prob_shift}), flush=True)
# 1445 tied embedding: same table both directions - correlated error
E_ = rng.standard_normal((V_, Dd)) * 0.05
Eq = q8(E_)
x = rng.standard_normal((NT, Dd))
ids = rng.integers(0, V_, NT)
log_ref = (x @ E_.T)
log_tied = (Eq[ids] * 0 + x) @ Eq.T   # input side uses quantised rows too (lookup), output side quantised
log_out_only = x @ Eq.T
log_in_only = Eq[ids] @ E_.T * 0 + (x + (Eq[ids] - E_[ids])) @ E_.T
print('RESULT 1445', json.dumps({'tied_both': float(rel(log_tied, log_ref)),
                                 'output_only': float(rel(log_out_only, log_ref)),
                                 'quadrature_expectation': float(math.sqrt(rel(log_out_only, log_ref) ** 2 + 0.026 ** 2))}), flush=True)
# 1466 tensor pair interaction in a 2-GEMM chain
W1 = rng.standard_normal((Dd, Dd)) * 0.09; W2 = rng.standard_normal((Dd, Dd)) * 0.09
X = rng.standard_normal((512, Dd))
R = X @ W1.T @ W2.T
d1 = rel(X @ q8(W1).T @ W2.T, R); d2 = rel(X @ W1.T @ q8(W2).T, R)
dboth = rel(X @ q8(W1).T @ q8(W2).T, R)
print('RESULT 1466', json.dumps({'solo1': float(d1), 'solo2': float(d2), 'both': float(dboth),
                                 'quadrature': float(math.hypot(d1, d2)), 'linear_sum': float(d1 + d2)}), flush=True)
# 1481 residual stream in FP8 at boundaries vs block internals in FP8
def chain_mode(mode):
    h = rng.standard_normal((256, Dd)); ref = h.copy()
    for Wm in blocks[:12]:
        ref = ref + (ref @ Wm.T) * 0.5
    h2 = h.copy()
    for Wm in blocks[:12]:
        if mode == 'residual':
            h2 = q8(h2) + (h2 @ Wm.T) * 0.5
        else:
            h2 = h2 + (h2 @ q8(Wm).T) * 0.5
    return float(rel(h2, ref))
print('RESULT 1481', json.dumps({'residual_fp8': chain_mode('residual'), 'internals_fp8': chain_mode('internals')}), flush=True)
print('DONE', flush=True)
