#!/usr/bin/env python3
"""Block-scale reference — AnyChip battery Layer 0.

Covers the roster's block-scaled family: E8M0 shared scales (OCP MX:
blocks of 32 elements, one E8M0 scale per block) and NVFP4's
two-level scheme (blocks of 16 E2M1 elements, one E4M3 scale per
block, one FP32 global scale per tensor). Element formats come from
genref.py. All scale arithmetic that decides a grade is exact
(Fraction) until the final dequantized value is requested as float.

E8M0 definition (OCP MX spec v1.0): 8-bit power-of-two scale,
bias 127; code 0xFF is NaN; code 0x00 is 2^-127. Encoding a scale
factor: round the requested power UP is NOT the spec -- the scale
stored is chosen by the quantizer (usually the exact power of two
>= amax/max_finite, clamped); this reference encodes a given
Fraction scale to the nearest representable power with ties and
overflow stated, and decodes exactly.
"""
import math
from fractions import Fraction
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from genref import GenFloat, FORMATS


# ---------------- E8M0 ----------------
class E8M0:
    name = 'E8M0'
    bias = 127

    @staticmethod
    def decode(code):
        """-> (kind, Fraction|None)"""
        if code == 0xFF:
            return ('nan', None)
        return ('finite', Fraction(2) ** (code - 127))

    @staticmethod
    def encode(x):
        """Fraction/float power-of-two request -> code. Exact powers
        encode exactly; non-powers round to the nearest power
        (ties to the larger code, stated); overflow -> NaN code is
        NEVER produced silently: returns ('saturate', 0xFE) with the
        kind flag so the caller records it."""
        if isinstance(x, float):
            if x != x:
                return 0xFF, 'nan'
            x = Fraction(x)
        if x <= 0:
            raise ValueError('E8M0 scale must be positive')
        # find k with 2^k <= x < 2^(k+1)
        k = x.numerator.bit_length() - x.denominator.bit_length()
        # adjust: Fraction comparisons are exact
        while Fraction(2) ** k > x:
            k -= 1
        while Fraction(2) ** (k + 1) <= x:
            k += 1
        lo, hi = Fraction(2) ** k, Fraction(2) ** (k + 1)
        chosen = k if (x - lo) < (hi - x) else k + 1  # ties -> up (stated)
        code = chosen + 127
        if code > 0xFE:
            return 0xFE, 'saturate'
        if code < 0:
            return 0, 'underflow-flush'  # below 2^-127: smallest code
        return code, 'finite'


def mx_quantize_block(values, elem: GenFloat, block=32):
    """One MX block: choose E8M0 scale = smallest power of two with
    amax/scale <= elem.max_finite (the standard MX choice), encode
    elements against it. Returns (scale_code, [elem codes],
    [dequantized Fractions]). Exact throughout."""
    assert len(values) == block
    vals = [Fraction(v) for v in values]
    amax = max(abs(v) for v in vals)
    maxf = elem.max_finite()
    if amax == 0:
        return 0, [0] * block, [Fraction(0)] * block  # scale 2^-127, zeros
    # need scale >= amax/maxf, a power of two
    need = amax / maxf
    k = 0
    while Fraction(2) ** k < need:
        k += 1
    while Fraction(2) ** (k - 1) >= need and k > -127:
        k -= 1
    scale = Fraction(2) ** k
    code, kind = E8M0.encode(scale)
    assert kind == 'finite', f'E8M0 scale out of range: {kind}'
    scale = E8M0.decode(code)[1]
    codes, deq = [], []
    for v in vals:
        c, _ = elem.encode(v / scale)
        codes.append(c)
        k2, dv = elem.decode(c)
        deq.append(dv * scale if k2 == 'finite' else dv)
    return code, codes, deq


# ---------------- NVFP4 (two-level) ----------------
_E4M3 = FORMATS['E4M3FN']
_E2M1 = FORMATS['E2M1']


def nvfp4_quantize_block(values, global_scale: Fraction, block=16):
    """NVFP4 block: per-block E4M3 scale s_b chosen so that
    amax/(global*s_b) <= E2M1.max_finite with s_b the largest
    representable E4M3 value not exceeding amax/(global*maxf)
    (round-down choice keeps elements in range; stated here because
    the vendor text leaves the rounding of the block scale to the
    quantizer). Returns (scale_code, [elem codes], [dequantized])."""
    assert len(values) == block
    vals = [Fraction(v) for v in values]
    amax = max(abs(v) for v in vals)
    maxf = _E2M1.max_finite()
    if amax == 0:
        return 0, [0] * block, [Fraction(0)] * block
    want = amax / (global_scale * maxf)  # ideal block scale
    # largest E4M3FN magnitude <= want (floor choice), min positive else
    mags = _E4M3.positive_magnitudes()
    cand = [c for v, c in mags if v <= want]
    if cand:
        scode = cand[-1]
        sval = dict((c, v) for v, c in mags)[scode]
    else:
        scode, sval = mags[0][1], mags[0][0]
    codes, deq = [], []
    eff = global_scale * sval
    for v in vals:
        c, _ = _E2M1.encode(v / eff)
        codes.append(c)
        k2, dv = _E2M1.decode(c)
        deq.append(dv * eff if k2 == 'finite' else dv)
    return scode, codes, deq
