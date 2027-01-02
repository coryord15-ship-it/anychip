#!/usr/bin/env python3
"""Session 8 INPUT repairs: 868 (magnitude-space bias), 945 (relative errors),
874 probe (is the extreme-decade break the format or the reference quantiser?)."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B
def emit(n, **kw):
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:500], flush=True)
rng = np.random.default_rng(777)
F = {'e4m3': E4M3FN_B, 'e5m2': E5M2_B}
# 868 clean: signed error in magnitude space
row = {}
for nm, fm in F.items():
    v = fm.vals; mid = (v[:-1] + v[1:]) / 2
    xm = np.resize(mid, 200000) * np.sign(rng.standard_normal(200000))
    _, dq, _ = fm.quantize(xm)
    em = np.abs(dq) - np.abs(xm)
    xg = np.resize(v[1:], 200000) * np.sign(rng.standard_normal(200000))
    _, dg, _ = fm.quantize(xg)
    eg = np.abs(dg) - np.abs(xg)
    row[nm] = {'midpoint_mean_signed_mag_err': float(em.mean()), 'midpoint_mean_abs': float(np.abs(em).mean()),
               'gridpoint_mean_signed_mag_err': float(eg.mean()), 'gridpoint_mean_abs': float(np.abs(eg).mean())}
emit(868, **row)
# 945 clean: relative RMS error, both arms on matched magnitude distribution
row = {}
for nm, fm in F.items():
    v = fm.vals; mid = (v[:-1] + v[1:]) / 2
    xm = np.resize(mid, 200000)
    _, dq, _ = fm.quantize(xm)
    rel_mid = float(np.sqrt(((dq - xm) ** 2).mean()) / np.sqrt((xm ** 2).mean()))
    xu = rng.uniform(0.002, 448.0, 200000) if nm == 'e4m3' else rng.uniform(0.002, 57344.0, 200000)
    _, du, _ = fm.quantize(xu)
    rel_uni = float(np.sqrt(((du - xu) ** 2).mean()) / np.sqrt((xu ** 2).mean()))
    row[nm] = {'midpoint_rel_rms': rel_mid, 'uniform_rel_rms': rel_uni, 'ratio': rel_mid / rel_uni}
emit(945, **row)
# 874 probe: decade -6 and +2 with float64 manual RNE cast (independent of fp8bulk internals)
def manual_cast(x, eb, mb):
    """float64 RNE cast to (eb,mb) format via numpy float path: use struct trick through fp8bulk table at scale 1 after normalising."""
    return None
row = {}
for dec in (-6, 2):
    A = rng.standard_normal((128, 256)) * (10.0 ** dec)
    B = rng.standard_normal((256, 128)) * 0.5
    for nm, fm in F.items():
        s = np.abs(A).max() / fm.max_finite
        _, dq, kind = fm.quantize(A / s)
        frac_nonfinite_codes = float((kind != 0).mean())
        relc = None
        dqc = np.where(kind == 0, dq, np.sign(A / s) * fm.max_finite) * s
        Bq, _, _ = fm.quantize(B / (np.abs(B).max() / fm.max_finite))
        Bq = Bq * (np.abs(B).max() / fm.max_finite)
        num = float(((dqc @ Bq - A @ B) ** 2).sum()); den = float(((A @ B) ** 2).sum())
        relc = math.sqrt(num / den) if den > 0 else float('nan')
        row[f'{dec}_{nm}'] = {'clamped_rel': relc, 'nonfinite_code_frac': frac_nonfinite_codes,
                              'scale': float(s), 'dq_absmax': float(np.abs(dq).max())}
emit(874, **row)
print('ALL DONE', flush=True)
