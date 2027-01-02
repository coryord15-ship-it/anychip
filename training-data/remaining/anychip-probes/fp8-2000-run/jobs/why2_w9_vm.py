#!/usr/bin/env python3
"""WHY phase session 2 — W9 (VM-side): mixed e4m3 x e5m2 error
(0.037 pure43 / 0.059 mixed / 0.074 pure52) — is 'grid decorrelation'
real? Synthetic grid-alignment experiment: operand streams constructed
on/off the two formats' grids; dot products accumulated in float64;
measured dot error vs the first-order independent-error prediction
built from the SAME realized operand errors.
R = measured / predicted: ~1 independence, >1 shared-grid inflation,
<1 decorrelation benefit."""
import sys, json
sys.path.insert(0, '~/workspace/anychip-probes/fp8-2000-run/harness')
import numpy as np
import fp8bulk

rng = np.random.default_rng(20270101)
F43 = fp8bulk.E4M3FN_B
F52 = fp8bulk.E5M2_B

def quant(F, x):
    codes, deq, kind = F.quantize_mag(np.abs(x))
    return np.where(x < 0, -deq, deq)

def stream(kind, n):
    if kind == 'rand':
        return np.exp(rng.normal(0, 0.7, n)) * rng.choice([-1.0, 1.0], n)
    if kind == 'on43':
        codes = rng.integers(1, 0x7E, n)  # finite e4m3 mag codes
        vals = np.asarray(F43.vals, dtype=np.float64)
        return vals[codes] * rng.choice([-1.0, 1.0], n)
    if kind == 'on52':
        codes = rng.integers(1, 0x7B, n)
        vals = np.asarray(F52.vals, dtype=np.float64)
        return vals[codes] * rng.choice([-1.0, 1.0], n)
    if kind == 'mid43':
        vals = np.asarray(F43.vals, dtype=np.float64)
        i = rng.integers(0, len(vals) - 1, n)
        return 0.5 * (vals[i] + vals[i + 1]) * rng.choice([-1.0, 1.0], n)
    raise ValueError(kind)

K, TRIALS = 1024, 1500
CELLS = [('rand', 'rand'), ('on43', 'on43'), ('on52', 'on52'),
         ('on43', 'on52'), ('mid43', 'mid43'), ('on43', 'rand'),
         ('on52', 'rand')]
FMTS = [('43', '43'), ('52', '52'), ('43', '52'), ('52', '43')]
FD = {'43': F43, '52': F52}
out = []
for (sa, sb) in CELLS:
    A = stream(sa, (TRIALS, K))
    B = stream(sb, (TRIALS, K))
    exact = np.einsum('ij,ij->i', A, B)
    rms_ex = float(np.sqrt(np.mean(exact ** 2)))
    for (fa, fb) in FMTS:
        Aq = quant(FD[fa], A)
        Bq = quant(FD[fb], B)
        got = np.einsum('ij,ij->i', Aq, Bq)
        err = float(np.sqrt(np.mean((got - exact) ** 2)) / rms_ex)
        eA = Aq - A
        eB = Bq - B
        # first-order independent prediction from realized operand errors
        u = eA * B
        v = A * eB
        pred = float(np.sqrt(np.mean(np.sum(u ** 2, axis=1) +
                                     np.sum(v ** 2, axis=1))) / rms_ex)
        # correlation between the two error-contribution series
        uu = (u - u.mean()).ravel()
        vv = (v - v.mean()).ravel()
        corr = float(np.dot(uu, vv) / (np.linalg.norm(uu) * np.linalg.norm(vv) + 1e-300))
        rec = {'A_stream': sa, 'B_stream': sb, 'fmtA': fa, 'fmtB': fb,
               'dot_err': round(err, 5), 'pred_indep': round(pred, 5),
               'R': round(err / pred, 3) if pred > 0 else None,
               'corr_uv': round(corr, 4),
               'op_err_A': round(float(np.sqrt(np.mean(eA ** 2)) /
                                       np.sqrt(np.mean(A ** 2))), 5),
               'op_err_B': round(float(np.sqrt(np.mean(eB ** 2)) /
                                       np.sqrt(np.mean(B ** 2))), 5)}
        out.append(rec)
        print(f"{sa:6s}x{sb:6s} fmt {fa}x{fb}: dot_err {err:.5f} pred {pred:.5f} "
              f"R {rec['R']} corr_uv {corr:+.4f} opErr {rec['op_err_A']:.4f}/{rec['op_err_B']:.4f}",
              flush=True)
with open('~/workspace/anychip-probes/fp8-2000-run/jobs/why2_w9_results.json', 'w') as f:
    json.dump(out, f, indent=1)
print('DONE', flush=True)
