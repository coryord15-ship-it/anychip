#!/usr/bin/env python3
"""Session-5 Layer 3 probe set: float32 bit patterns + definition-
expected FP8 codes. Definition = refs/genref.py (OCP semantics),
with the FNUZ finite-over-range rule as established by battery
sessions 2-3 directed probes (the lane-verified rule genref's
encoder does not implement for finite inputs): FNUZ rounds over
a ladder whose next rung above max finite is the NaN code 0x80 --
x >= top midpoint -> 0x80 (the midpoint itself is already NaN);
below it, RNE with clamp at max finite. E4M3FN definition is
OCP saturate (over-range -> max finite code; NaN in -> 0x7F).
E5M2 is IEEE (over-range at/above the top midpoint -> Inf).
Output: s5_probes.json {bits, classes, expected{fmt:[codes]}}."""
import json, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from fractions import Fraction
from genref import FORMATS

def f32(x):
    return struct.unpack('<f', struct.pack('<f', float(x)))[0]
def bits_of(x):
    return struct.unpack('<I', struct.pack('<f', float(x)))[0]

probes = []  # (value_float32, class)
def add(x, cls):
    probes.append((f32(x), cls))

# specials
for v, nm in ((0.0, 'zero'), (float('inf'), 'inf'), (float('nan'), 'nan')):
    add(v, 'special_' + nm)
    if v != 0.0:
        add(-v, 'special_' + nm)
    else:
        add(-0.0, 'special_negzero')

FMTS = ('E4M3FN', 'E5M2', 'E4M3FNUZ', 'E5M2FNUZ')
# exact positive magnitudes + all midpoints, both signs
for nm in FMTS:
    g = FORMATS[nm]
    mags = g.positive_magnitudes()
    vals = [v for v, _ in mags if v > 0]
    for v in vals:
        add(float(v), 'exact')
        add(-float(v), 'exact')
    for a, b in zip(vals, vals[1:]):
        add(float((a + b) / 2), 'midpoint')
        add(-float((a + b) / 2), 'midpoint')
    # top boundary ladder (multiples/fractions around max + midpoint)
    top = float(g.max_finite())
    mid = float((mags[-1][0] + (mags[-1][0] - mags[-2][0]) / 2))
    for v in (top * 0.999, top, (top + mid) / 2, mid * 0.999999, mid,
              mid * 1.000001, mid * 1.01, top * 2, top * 16, 65520.0,
              70000.0, 1e30):
        add(v, 'boundary')
        add(-v, 'boundary')
    # subnormal floor ladder
    mp = float(g.min_positive())
    for v in (mp, mp / 2, mp * 0.499, mp * 0.501, mp * 1.5, mp * 2.5, mp / 4):
        add(v, 'subnormal')
        add(-v, 'subnormal')
# FP16/BF16 directed extras
for v in (65504.0, 65519.0, 65520.0, 65521.0, 65535.0, 65536.0, 70000.0,
          2.0 ** -14, 2.0 ** -15, 2.0 ** -24, 2.0 ** -25, 3 * 2.0 ** -25,
          5 * 2.0 ** -25, 6.104e-5, 6.0e-5, 1.00048828125, 1.00146484375,
          1.00390625, 3.4028235e38, 1e30, 1e-30):
    add(v, 'f16bf16')
    add(-v, 'f16bf16')
# random sweep (seeded): weight-like, unit, hot, log-spread
rng = np.random.default_rng(20270101)
for arr, cls in ((rng.normal(0, 0.03, 1024), 'rand_weight'),
                 (rng.normal(0, 1.0, 1024), 'rand_unit'),
                 (rng.normal(0, 300.0, 1024), 'rand_hot'),
                 (np.exp(rng.uniform(np.log(2.0 ** -30), np.log(2.0 ** 30), 1024))
                  * rng.choice([-1.0, 1.0], 1024), 'rand_logspread')):
    for v in arr:
        add(float(v), cls)

# dedupe on bits, keep first class
seen = {}
for v, cls in probes:
    b = bits_of(v)
    if b not in seen:
        seen[b] = (v, cls)
items = sorted(seen.items())
bits = [b for b, _ in items]
vals = [v for _, (v, _) in items]
classes = [c for _, (_, c) in items]

def expected_code(nm, x):
    g = FORMATS[nm]
    if x != x:  # NaN input
        return {'E4M3FN': 0x7F, 'E5M2': 0x7D,
                'E4M3FNUZ': 0x80, 'E5M2FNUZ': 0x80}[nm]
    if nm.endswith('FNUZ'):
        if x in (float('inf'), float('-inf')):
            return 0x80
        mags = g.positive_magnitudes()
        top_mid = mags[-1][0] + (mags[-1][0] - mags[-2][0]) / 2
        if abs(Fraction(x)) >= top_mid:
            return 0x80 if x > 0 else 0x80  # NaN code is signless here
        code, _ = g.encode(x)
        return code
    code, _ = g.encode(x)
    return code

expected = {}
for nm in FMTS:
    expected[nm] = [expected_code(nm, v) for v in vals]
# -0.0 handling: genref loses the sign of zero through Fraction;
# fix the -0.0 rows by definition (FN/IEEE keep the sign bit,
# FNUZ has a single zero at 0x00).
for i, b in enumerate(bits):
    if b == 0x80000000:
        expected['E4M3FN'][i] = 0x80
        expected['E5M2'][i] = 0x80
        expected['E4M3FNUZ'][i] = 0x00
        expected['E5M2FNUZ'][i] = 0x00

import base64
legend = sorted(set(classes))
cidx = {c: i for i, c in enumerate(legend)}
out = {'bits_b64': base64.b64encode(np.array(bits, dtype='<u4').tobytes()).decode(),
       'class_legend': legend,
       'class_codes': ''.join(chr(65 + cidx[c]) for c in classes),
       'expected_b64': {nm: base64.b64encode(
           np.array(codes, dtype=np.uint8).tobytes()).decode()
           for nm, codes in expected.items()},
       'n': len(bits)}
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), 's5_probes.json')
with open(dst, 'w') as fh:
    json.dump(out, fh)
from collections import Counter
print('probes:', len(bits), Counter(classes))
