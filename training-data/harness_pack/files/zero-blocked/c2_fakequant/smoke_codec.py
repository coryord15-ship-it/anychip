#!/usr/bin/env python3
"""Local (VM, NumPy-only) self-test for the C2 codec. Must pass before any
PC smoke is worth firing. Checks: exhaustive roundtrip, house spot values,
clamp-before-cast saturation, NaN never erased silently."""
import sys
import numpy as np
sys.path.insert(0, '~/workspace/anychip-probes/fp8-2000-run/harness')
sys.path.insert(0, '~/workspace/anychip-probes/fp8-2000-run/zero-blocked/c2_fakequant')
from fractions import Fraction
import fp8ref
from codec import E4M3FN, E5M2, fake_quant_array

fails = []

# 1) decode LUT agrees with the exact Fraction reference on every code
for codec, ref in ((E4M3FN, fp8ref.E4M3FN), (E5M2, fp8ref.E5M2)):
    for c in range(256):
        kind, val = ref.decode(c)
        got = codec.lut[c]
        if kind == 'finite' and float(val) != got:
            fails.append(f'{codec.name} decode {c:#x}: ref {float(val)} != lut {got}')
        if kind == 'inf' and not np.isinf(got):
            fails.append(f'{codec.name} decode {c:#x}: ref inf != {got}')
        if kind == 'nan' and not np.isnan(got):
            fails.append(f'{codec.name} decode {c:#x}: ref nan != {got}')

# 2) encode(decode(c)) == c for every finite code (RNE roundtrip)
for codec in (E4M3FN, E5M2):
    finite = np.array([c for c in range(256) if np.isfinite(codec.lut[c])], dtype=np.uint8)
    back = codec.encode(codec.decode(finite))
    if not np.array_equal(back, finite):
        bad = finite[back != finite][:5]
        fails.append(f'{codec.name} roundtrip mismatch at {bad}')

# 3) encode agrees with fp8ref.quantize on a value sweep (finite outputs)
rng = np.random.default_rng(7)
sweep = np.concatenate([rng.standard_normal(20000) * 3, rng.standard_normal(2000) * 300,
                        [0.0, -0.0, 448.0, 464.0, 1000.0, 57344.0, 61440.0, 1e30, -1e30]])
for codec, ref in ((E4M3FN, fp8ref.E4M3FN), (E5M2, fp8ref.E5M2)):
    got = codec.encode(sweep)
    for v, g in zip(sweep, got):
        if v == 0.0:
            continue  # -0.0: fp8ref.quantize() shortcuts to 0x00; the measured lanes
            # (fp8run-FMT.md#11) preserve sign -> 0x80. Codec follows the lanes; checked below.
        rc = ref.quantize(Fraction(float(v)))
        if rc != int(g):
            fails.append(f'{codec.name} encode {v}: ref {rc:#x} != {int(g):#x}')
            break

# 3b) signed zero follows the measured lanes (FMT#11): -0.0 -> 0x80 in both formats
for codec in (E4M3FN, E5M2):
    if int(codec.encode(np.array([-0.0]))[0]) != 0x80:
        fails.append(f'{codec.name} -0.0 did not encode to 0x80 (lane behaviour)')

# 4) clamp-before-cast: over-range finite saturates in FN, never NaN
out = E4M3FN.encode(np.array([500.0, 1e9, -1e9]))
if not np.all(np.isfinite(E4M3FN.decode(out))):
    fails.append('E4M3FN over-range did not saturate to finite')
if E4M3FN.decode(out)[0] != 448.0:
    fails.append(f'E4M3FN 500 -> {E4M3FN.decode(out)[0]}, want 448')

# 5) NaN policy: NaN in -> NaN code out, and the mask reports it (W36)
codes, mask = E4M3FN.encode_with_mask(np.array([np.nan, 1.0, -np.nan]))
if not mask[0] or not mask[2] or mask[1]:
    fails.append('NaN mask wrong')
if not (np.isnan(E4M3FN.decode(codes)[0]) and np.isnan(E4M3FN.decode(codes)[2])):
    fails.append('NaN did not survive as a NaN code (silent erasure!)')

# 6) fake_quant_array: per-tensor on a weight-like array, error in house range
w = rng.standard_normal((256, 256)) * 0.05
dq, info = fake_quant_array(w, E4M3FN, 'per-tensor')
rel = np.sqrt(np.mean((dq - w) ** 2)) / np.sqrt(np.mean(w ** 2))
print(f'per-tensor e4m3fn relRMS {rel:.4f} (house band ~0.026-0.034), nan_inputs={info["nan_inputs"]}')
if not (0.015 < rel < 0.05):
    fails.append(f'relRMS out of band: {rel}')
dqb, _ = fake_quant_array(w, E4M3FN, 'block', block=32)
relb = np.sqrt(np.mean((dqb - w) ** 2)) / np.sqrt(np.mean(w ** 2))
print(f'block-32 e4m3fn relRMS {relb:.4f} (should beat per-tensor)')
if not relb < rel:
    fails.append('block-32 did not beat per-tensor')

if fails:
    print('SMOKE FAIL'); [print(' -', f) for f in fails[:20]]; sys.exit(1)
print('SMOKE PASS: codec matches fp8ref exactly; NaN policy holds')
