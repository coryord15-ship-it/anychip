#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 5, accum_lab2b: #304 rerun with the cast confound removed.
Lab2's version cast fp64 inputs to fp32 as part of the measurement, so the
cast error swamped the scale-multiply error it was meant to isolate
(pow2_exact came back False for an artefact reason). Here the inputs ARE fp32
values (exact by construction); each is multiplied in fp32 by a pow2 scale
and by an arbitrary scale, and compared against the exact fp64 product of the
same fp32 input - isolating the multiply's own rounding."""
import json, time
import numpy as np

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
R = {}
rng = np.random.default_rng(304)
xf = rng.standard_normal(1_000_000).astype(np.float32)
x64 = xf.astype(np.float64)

def relerr(a, ref):
    return float(np.sqrt(np.mean((a - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))

y_pow2 = (xf * np.float32(2.0 ** -3)).astype(np.float64)
ref_pow2 = x64 * (2.0 ** -3)
s_arb = np.float32(0.0371)
y_arb = (xf * s_arb).astype(np.float64)
ref_arb = x64 * float(s_arb)
R['304'] = {'pow2_scale_application_err': relerr(y_pow2, ref_pow2),
            'pow2_exact': bool(np.all(y_pow2 == ref_pow2)),
            'arbitrary_scale_application_err': relerr(y_arb, ref_arb),
            'arbitrary_inexact_share': float(np.mean(y_arb != ref_arb)),
            'note': 'inputs are exact fp32 values; only the scale multiply is measured (lab2 cast confound removed)'}
with open(f'{OUTD}/accum_lab2b.json', 'w') as f:
    json.dump(R, f, indent=1, default=float)
print(json.dumps(R), flush=True)
print('ACCUM LAB2B DONE', flush=True)
