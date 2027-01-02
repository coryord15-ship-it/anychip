#!/usr/bin/env python3
"""Session 9 repair for MOE #1426. v1's allocation loop was degenerate
(the first-ranked expert took the whole rank budget) and its experts were
distribution-identical, so the sensitivity ranking was noise. v2 gives
experts heterogeneous weight structure (spread solo damages), and both
allocation rules spread the same rank-16 budget 8/4/2/2 over their top 4.
Verdict = heat-weighted damage after adapters, sensitivity-rule vs
heat-rule."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B

CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/train_moe2.jsonl')
def q8(x, f=E4M3FN_B):
    a = np.abs(x).max()
    if a == 0: return x.copy()
    s = a / f.max_finite
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s

rng = np.random.default_rng(302)
NE2, D2 = 8, 128
experts = []
for e in range(NE2):
    W = rng.standard_normal((D2, D2)) * (0.22 + 0.05 * e)
    if e in (1, 5):      # outlier-channel experts: heavier tails, worse FP8 damage
        W[:, :6] *= 5.0
    if e == 6:           # wide-range expert
        W *= 2.2
    experts.append(W)
heat = np.array([0.30, 0.22, 0.16, 0.12, 0.08, 0.06, 0.04, 0.02])
x = rng.standard_normal((4096, D2))
solo = []
for e in range(NE2):
    ref = np.maximum(x @ experts[e], 0)
    got = np.maximum(x @ q8(experts[e]), 0)
    solo.append(float(np.sqrt((((ref - got) ** 2).sum()) / ((ref ** 2).sum()))))
solo = np.array(solo)
def adapter_damage(e, r, n=2048):
    if r == 0: return solo[e]
    xx = rng.standard_normal((n, D2))
    ref = np.maximum(xx @ experts[e], 0)
    got = np.maximum(xx @ q8(experts[e]), 0)
    resid = ref - got
    A = np.linalg.lstsq(xx, resid, rcond=None)[0]
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    approx = (xx @ (U[:, :r] * S[:r]) @ Vt[:r])
    return float(np.sqrt((((resid - approx) ** 2).sum()) / ((ref ** 2).sum())))
def allocate(order):
    alloc = np.zeros(NE2, int)
    for give, e in zip((8, 4, 2, 2), order[:4]):
        alloc[e] = give
    return alloc
res = {}
base = float((heat * solo).sum())
for name, order in [('by_sensitivity', np.argsort(-solo)), ('by_heat', np.argsort(-heat))]:
    alloc = allocate(order)
    tot = float(sum(heat[e] * adapter_damage(e, alloc[e]) for e in range(NE2)))
    res[name] = {'weighted_damage_after': round(tot, 5), 'recovery_share': round(1 - tot / base, 4),
                 'alloc': alloc.tolist()}
row = {'n': 1426, 'solo_damage': [round(float(v), 4) for v in solo], 'heat': heat.tolist(), **res,
       'weighted_damage_before': round(base, 5),
       'note': 'v2 (v1 allocation was degenerate and its experts distribution-identical - superseded): heterogeneous experts, rank-16 budget spread 8/4/2/2 over each rule\'s top 4; verdict = heat-weighted FP8 damage recovered by sensitivity-ranked vs heat-ranked adapter allocation'}
with open(CKP, 'a') as f: f.write(json.dumps(row, default=float) + '\n')
print('RESULT 1426 ' + json.dumps(res, default=float), flush=True)
print('ALL DONE', flush=True)
