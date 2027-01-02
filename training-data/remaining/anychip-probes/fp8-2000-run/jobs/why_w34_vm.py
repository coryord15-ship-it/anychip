#!/usr/bin/env python3
"""WHY phase W34 (VM-side, exact-lane) — e4m3/e5m2 error anti-correlation
(#772: rho = -0.239 on identical inputs). Test the grid-interleaving story:
compute signed rounding errors of both formats over a dense sweep, correlate,
and bin the joint sign pattern by position within the e4m3 cell and by binade.
Uses the campaign's fp8bulk lane (proven == fp8ref on finite values, #1888)."""
import sys, json
sys.path.insert(0, '~/workspace/anychip-probes/fp8-2000-run/harness')
import numpy as np
import fp8bulk

rng = np.random.default_rng(20270101)
# dense sweep: log-uniform over [2^-12, 2^7] (both formats in play), both signs
n = 400_000
x = np.exp(rng.uniform(np.log(2**-12), np.log(2**7), n)) * rng.choice([-1.0, 1.0], n)
x = x.astype(np.float64)

F43 = fp8bulk.E4M3FN_B
F52 = fp8bulk.E5M2_B

def signed_err(F, x):
    codes, deq, kind = F.quantize_mag(np.abs(x))
    deq = np.where(x < 0, -deq, deq)
    return deq - x, codes

e43, c43 = signed_err(F43, x)
e52, c52 = signed_err(F52, x)
ok = np.isfinite(e43) & np.isfinite(e52)
rho = float(np.corrcoef(e43[ok], e52[ok])[0, 1])
print(f'sweep n={ok.sum()}  rho(signed errors) = {rho:.4f}', flush=True)

# sign agreement rate
agree = float(np.mean(np.sign(e43[ok]) == np.sign(e52[ok])))
print(f'sign agreement = {agree:.4f} (0.5 = independent)', flush=True)

# position within the e4m3 cell: use the e4m3 table bracket
vals = np.asarray(F43.vals, dtype=np.float64)  # ascending magnitudes
ax = np.abs(x)
idx = np.searchsorted(vals, ax)
idx = np.clip(idx, 1, len(vals) - 1)
lo, hi = vals[idx - 1], vals[idx]
frac = np.where(hi > lo, (ax - lo) / np.maximum(hi - lo, 1e-300), 0.0)
bins = {}
for name, m in [('frac<0.25', frac < 0.25), ('0.25-0.5', (frac >= 0.25) & (frac < 0.5)),
                ('0.5-0.75', (frac >= 0.5) & (frac < 0.75)), ('frac>=0.75', frac >= 0.75)]:
    mm = m & ok
    if mm.sum() > 100:
        bins[name] = {'n': int(mm.sum()),
                      'rho': float(np.corrcoef(e43[mm], e52[mm])[0, 1]),
                      'mean_e43': float(np.mean(e43[mm])), 'mean_e52': float(np.mean(e52[mm]))}
    print(name, bins.get(name), flush=True)

# by binade: does the sign of rho flip with exponent parity? (grids align differently per binade)
expo = np.floor(np.log2(ax)).astype(int)
per = {}
for e in range(-12, 8):
    mm = ok & (expo == e)
    if mm.sum() > 500:
        per[e] = float(np.corrcoef(e43[mm], e52[mm])[0, 1])
print('rho by binade:', {k: round(v, 3) for k, v in per.items()}, flush=True)
out = {'rho': rho, 'sign_agree': agree, 'bins': bins, 'rho_by_binade': per}
with open('~/workspace/anychip-probes/fp8-2000-run/jobs/why_w34_results.json', 'w') as f:
    json.dump(out, f, indent=1)
print('DONE', flush=True)
