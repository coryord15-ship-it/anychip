#!/usr/bin/env python3
"""FP8-2000 session 8, INPUT tail (VM numpy): 879 adversarial search, 950 chained layers.
Clamped metric, overflow shares printed."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B
OUTP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/input_vm2.jsonl')
CK = open(OUTP, 'a')
def emit(n, **kw):
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:400], flush=True)
def q(x, f):
    a = np.abs(x).max(); s = a / f.max_finite if a > 0 else 1.0
    _, dq, kind = f.quantize(x / s)
    dqc = np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s
    return dqc, s, float((kind != 0).mean())
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
rng = np.random.default_rng(2027)
M, K, N = 128, 256, 128
B = rng.standard_normal((K, N)) * 0.5
Bq, _, _ = q(B, E4M3FN_B)
def gerr(A, f=E4M3FN_B):
    Aq, _, _ = q(A, f)
    return rel(Aq @ Bq, A @ B)
# ---- 879: bounded adversarial search (in-range constructions only)
base = gerr(rng.standard_normal((M, K)))
cands = {}
v = E4M3FN_B.vals; mid = (v[:-1] + v[1:]) / 2
for trial in range(60):
    kind = trial % 4
    if kind == 0:      # midpoint clusters at random scale
        sc = 10 ** rng.uniform(-2, 1.5)
        A = np.resize(mid, M * K).reshape(M, K) * sc * np.sign(rng.standard_normal((M, K)))
    elif kind == 1:    # two-point distribution on adjacent codes
        i = rng.integers(5, 120); p = rng.uniform(0.1, 0.9)
        A = np.where(rng.random((M, K)) < p, v[i], v[i + 1]) * np.sign(rng.standard_normal((M, K)))
        A = A * 10 ** rng.uniform(-1, 1)
    elif kind == 2:    # gaussian with a few % at the top code edge (in-range)
        A = rng.standard_normal((M, K)); A.ravel()[rng.choice(M * K, M * K // 50, replace=False)] = 400.0
    else:              # quantised-then-perturbed: values a hair off codes
        A = np.resize(v[1:], M * K).reshape(M, K) * (1 + rng.uniform(0.01, 0.49)) * np.sign(rng.standard_normal((M, K)))
    cands.setdefault(['midpoints', 'twopoint', 'edge_mass', 'off_code'][kind], []).append(gerr(A))
worst = {k: float(max(vv)) for k, vv in cands.items()}
emit(879, gaussian_baseline=float(base), worst_by_construction=worst,
     worst_overall=float(max(worst.values())), ratio=float(max(worst.values()) / base))
# ---- 950: chained layers, FP8-fed vs exact-fed
def run_chain(feed_fp8, layers=12, d=256):
    x = rng.standard_normal((64, d))
    errs, dists = [], []
    xref = x.copy()
    xc = x.copy()
    for L in range(layers):
        W = rng.standard_normal((d, d)) / math.sqrt(d)
        yref = np.tanh(xref @ W)
        yc = np.tanh(xc @ W)
        if feed_fp8:
            yc, _, _ = q(yc, E4M3FN_B)
        errs.append(rel(yc, yref))
        dists.append(float(abs(yc.std() - yref.std()) / yref.std() + abs(yc.mean() - yref.mean())))
        xref, xc = yref, yc
    return errs, dists
ef, df = run_chain(True); ee, de = run_chain(False)
emit(950, fp8_fed_err_per_layer=[round(float(x), 4) for x in ef],
     exact_fed_err_per_layer=[round(float(x), 4) for x in ee],
     fp8_fed_final_err=float(ef[-1]), exact_fed_final_err=float(ee[-1]),
     fp8_fed_dist_drift_final=float(df[-1]), exact_fed_dist_drift_final=float(de[-1]))
print('ALL DONE', flush=True)
