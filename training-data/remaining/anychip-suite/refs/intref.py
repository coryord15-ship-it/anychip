#!/usr/bin/env python3
"""Integer / ternary / binary reference — AnyChip battery Layer 0.

Integers have no specials; their boundary semantics are the two
overflow policies, and BOTH are recorded because lanes differ:
  'saturate' : clamp to [min, max] (torch/llama.cpp quantize lanes)
  'wrap'     : two's-complement wraparound (raw C casts, some kernels)
Quantization to an integer grid uses a scale (and optional zero
point); the reference quantize here is exact (Fraction scale),
RNE at the .5 boundary, then the stated overflow policy.

Ternary: values in {-1, 0, +1}. The reference defines the VALUE
semantics and the quantize threshold rule (the splits-era house
rule: |x| <= t -> 0 with t = amax/2 over the quantization group,
stated, since stored cost is implementation-defined per the
roster -- packing is NOT part of the definition graded here).
Binary: values in {-1, +1} by sign (zero maps to +1, stated).
"""
from fractions import Fraction


class IntRef:
    def __init__(self, name, bits, signed=True):
        self.name, self.bits, self.signed = name, bits, signed
        if signed:
            self.min, self.max = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        else:
            self.min, self.max = 0, 2 ** bits - 1

    def apply_overflow(self, q, policy):
        assert policy in ('saturate', 'wrap')
        if policy == 'saturate':
            return max(self.min, min(self.max, q))
        span = 2 ** self.bits
        q = q % span
        if self.signed and q >= 2 ** (self.bits - 1):
            q -= span
        return q

    def quantize(self, x: Fraction, scale: Fraction, policy='saturate',
                 zero_point=0):
        """x/scale rounded RNE to an integer code, then policy."""
        v = x / scale + zero_point
        fl = v.numerator // v.denominator
        frac = v - fl
        if frac > Fraction(1, 2) or (frac == Fraction(1, 2) and fl % 2 == 1):
            fl += 1
        return self.apply_overflow(fl, policy)

    def dequantize(self, code, scale: Fraction, zero_point=0):
        return (code - zero_point) * scale


INTS = {
    'INT64': IntRef('INT64', 64), 'INT32': IntRef('INT32', 32),
    'INT16': IntRef('INT16', 16), 'INT8': IntRef('INT8', 8),
    'INT4': IntRef('INT4', 4), 'UINT8': IntRef('UINT8', 8, signed=False),
}


def ternary_quantize(values, threshold=None):
    """Group rule: t = amax/2 over the group unless given.
    Returns (codes in {-1,0,1}, amax). Dequant rule is stated in
    ternary_dequantize: code * amax, which with t = amax/2 is the
    minimax 3-level reconstruction on [-amax, amax]."""
    vals = [Fraction(v) for v in values]
    amax = max(abs(v) for v in vals) if vals else Fraction(0)
    t = threshold if threshold is not None else amax / 2
    codes = [0 if abs(v) <= t else (1 if v > 0 else -1) for v in vals]
    return codes, amax


def ternary_dequantize(codes, amax):
    """The battery's stated rule: dequant = code * amax (levels
    {-amax, 0, +amax}). No universal convention exists; this one is
    recorded wherever a ternary grade is quoted."""
    return [Fraction(c) * amax for c in codes]


def binary_quantize(values):
    return [1 if Fraction(v) >= 0 else -1 for v in values]
