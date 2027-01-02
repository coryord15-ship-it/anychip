"""sim_extension.py - AnyChip card 9: simulator extension for the four
formats format_simulator cannot represent as plain binary float layouts:
posit8, posit16, hif8, bf16_stochastic.

Staging copy only - the repo at ~/workspace/repo-fix/anychip is untouched.

POSIT parameters come from the registry (dtype_registry.json):
  posit8  = posit<8,0>   (anatomy es=0)
  posit16 = posit<16,1>  (anatomy es=1)   <-- registry says es=1, NOT the
                                             es=2 default in the task brief
HiF8 is implemented from the published encoding:
  - Luo et al., "Ascend HiFloat8 Format for Deep Learning" (arXiv:2409.16626)
  - GCC "Technical specification of HiFloat8 data format"
    (hifloat.gccorg.com/docs/en/hifloat8/format/
     technical_specification_of_hifloat8_data_format.html)
  Spec decisions taken (documented in the results files):
  * dot-field prefix codes and exponent/mantissa splits exactly per
    spec Table 2; exponent is sign-magnitude with a hidden leading 1;
  * DML (denormal) values are 2**(M-23), M in 1..7 (exponents -22..-16),
    significand exactly 1.0 - there are NO fractional DML values;
  * specials: zero = 0x00 (single zero, no -0), NaN = 0x80,
    +/-Inf = dot=11, exponent field 0111, mantissa 1 (0x6F / 0xEF);
    consequently max finite = 2**15 * 1.0 = 32768 (E=+15, M=0);
  * rounding = round-to-nearest, ties-to-even (the spec's "RTN" mode;
    the spec also allows RHA - RTN was chosen to match the house
    simulator's IEEE-style rounding);
  * overflow = saturation mode (spec Table 5): magnitudes past the
    rounding boundary clamp to +/-32768, inputs inf/nan map to the
    HiF8 inf/NaN patterns. (In non-saturation mode they would map to
    inf; no graded value comes near either boundary.)
bf16_stochastic: bf16 grid, stochastic rounding with a seeded
random.Random; decode is the plain bf16 value. Unbiased by construction:
P(round up) = (x - lo) / (hi - lo) on the bf16 grid neighbouring x.

Posit and HiF8 quantization are both implemented as "nearest value in
the exact decoded codebook, ties to the even (LSB=0) pattern", which is
exactly round-to-nearest-even over each format's representable set.
Codebooks are built by decoding every bit pattern, so encode/decode
consistency is structural, and validation re-checks it exhaustively.
"""
import math
import random
from bisect import bisect_left
from fractions import Fraction

# ---------------------------------------------------------------- posits

def posit_decode(pattern, nbits, es):
    """Decode one posit<nbits,es> pattern (int, unsigned storage) to a
    float. Returns float('nan') for the NaR pattern. Exact: the value is
    built as a Fraction and converted once (posit16 values are exactly
    representable in float64)."""
    mask = (1 << nbits) - 1
    pattern &= mask
    if pattern == 0:
        return 0.0
    if pattern == (1 << (nbits - 1)):
        return float("nan")  # NaR
    sign = 1
    p = pattern
    if p >> (nbits - 1):  # negative: two's complement the whole pattern
        sign = -1
        p = (-p) & mask
    # p now holds the magnitude pattern in the low nbits-1 bits + sign bit 0.
    # Work on a bit list, MSB (bit nbits-2) first.
    bits = [(p >> i) & 1 for i in range(nbits - 2, -1, -1)]
    # Regime: run of identical bits starting at bits[0].
    rbit = bits[0]
    run = 0
    while run < len(bits) and bits[run] == rbit:
        run += 1
    if rbit == 1:
        k = run - 1
    else:
        k = -run
    idx = run + 1  # skip the terminating opposite bit (if present)
    if idx > len(bits):
        idx = len(bits)
    # Exponent: next es bits, left-aligned (missing low bits are zero).
    e = 0
    for j in range(es):
        e <<= 1
        if idx + j < len(bits):
            e |= bits[idx + j]
    idx += es
    # Fraction: remaining bits.
    frac_bits = bits[idx:]
    frac = Fraction(0, 1)
    for j, b in enumerate(frac_bits):
        if b:
            frac += Fraction(1, 1 << (j + 1))
    useed_pow = (1 << es) * k  # value = 2**(2**es * k + e) * (1+frac)
    val = Fraction(2, 1) ** (useed_pow + e) * (1 + frac)
    return sign * float(val)


def _build_codebook(decode_fn, nbits):
    """Sorted list of (value, pattern) for every finite pattern."""
    entries = []
    for pat in range(1 << nbits):
        v = decode_fn(pat)
        if math.isfinite(v):
            entries.append((v, pat))
    entries.sort()
    return entries


class _NearestQuantizer:
    """Round-to-nearest-even over a decoded codebook."""

    def __init__(self, entries):
        self.values = [v for v, _ in entries]
        self.patterns = [p for _, p in entries]

    def encode(self, x):
        if math.isnan(x):
            return None  # caller maps to its NaR/NaN pattern
        vals = self.values
        i = bisect_left(vals, x)
        cands = []
        if i < len(vals):
            cands.append(i)
        if i > 0:
            cands.append(i - 1)
        if not cands:  # pragma: no cover - codebooks are never empty
            raise ValueError("empty codebook")
        best = min(cands, key=lambda j: (abs(vals[j] - x), self.patterns[j] & 1))
        return self.patterns[best]

    def quantize(self, x):
        if math.isnan(x):
            return float("nan")
        if math.isinf(x):  # saturate to the codebook extreme on that side
            return self.values[-1] if x > 0 else self.values[0]
        return self._value_of(self.encode(x))

    def _value_of(self, pattern):
        # patterns are unique per value in both formats (single zero,
        # no duplicate encodings), so a dict lookup is exact.
        return self._by_pattern[pattern]

    def attach(self):
        self._by_pattern = {p: v for v, p in zip(self.values, self.patterns)}
        return self


def make_posit(nbits, es):
    entries = _build_codebook(lambda p: posit_decode(p, nbits, es), nbits)
    q = _NearestQuantizer(entries).attach()
    useed = 2 ** (2 ** es)
    info = {
        "nbits": nbits, "es": es, "useed": useed,
        "maxpos": float(useed ** (nbits - 2)),
        "minpos": float(useed ** (-(nbits - 2))),
        "distinct_finite_values": len(entries),
        "nar_pattern": 1 << (nbits - 1),
    }
    return q, info


POSIT8 = make_posit(8, 0)    # registry: posit<8,0>
POSIT16 = make_posit(16, 1)  # registry: posit<16,1>

# ------------------------------------------------------------------ HiF8
# Layout after the sign bit (7 bits remain), per GCC spec Table 2/3:
#   dot prefix '01'   -> D=2: exp 2 bits, mantissa 3 bits, E in +/-[2,3]
#   dot prefix '10'   -> D=3: exp 3 bits, mantissa 2 bits, E in +/-[4,7]
#   dot prefix '11'   -> D=4: exp 4 bits, mantissa 1 bit,  E in +/-[8,15]
#   dot prefix '001'  -> D=1: exp 1 bit (SE only), mantissa 3, E in +/-1
#   dot prefix '0001' -> D=0: exp 0 bits, mantissa 3 bits, E = 0
#   dot prefix '0000' -> DML: mantissa 3 bits M: 0 = zero/NaN (by sign),
#                        1..7 -> value 2**(M-23)
# Exponent (D>=1) is sign-magnitude: stored = {SE, magnitude bits below a
# hidden leading 1}; magnitude = 2**(D-1) + stored_low_bits.

def hif8_decode(pattern):
    pattern &= 0xFF
    sign = -1.0 if pattern & 0x80 else 1.0
    rest = pattern & 0x7F
    top2 = rest >> 5
    if top2 == 0b01:
        D, exp_bits, mant_bits = 2, (rest >> 3) & 0x3, rest & 0x7
    elif top2 == 0b10:
        D, exp_bits, mant_bits = 3, (rest >> 2) & 0x7, rest & 0x3
    elif top2 == 0b11:
        D, exp_bits, mant_bits = 4, (rest >> 1) & 0xF, rest & 0x1
        if exp_bits == 0b0111 and mant_bits == 1:
            return sign * float("inf")
    elif top2 == 0b00:
        top3 = rest >> 4
        if top3 == 0b001:  # '001' prefix, D=1
            D, exp_bits, mant_bits = 1, (rest >> 3) & 0x1, rest & 0x7
        else:
            top4 = rest >> 3
            if top4 == 0b0001:  # D=0
                return sign * (1.0 + (rest & 0x7) / 8.0)  # E=0
            if top4 == 0b0000:  # DML
                m = rest & 0x7
                if m == 0:
                    return float("nan") if sign < 0 else 0.0
                return sign * 2.0 ** (m - 23)
            raise ValueError(f"bad HiF8 prefix in pattern {pattern:#x}")
    else:  # pragma: no cover
        raise ValueError("unreachable")
    if D == 1:
        magnitude = 1
        se = exp_bits & 1
        mant_width = 3
    else:
        se = (exp_bits >> (D - 1)) & 1
        low = exp_bits & ((1 << (D - 1)) - 1)
        magnitude = (1 << (D - 1)) + low
        mant_width = {2: 3, 3: 2, 4: 1}[D]
    e = -magnitude if se else magnitude
    return sign * (2.0 ** e) * (1.0 + mant_bits / (2.0 ** mant_width))


_hif8_entries = _build_codebook(hif8_decode, 8)
HIF8 = _NearestQuantizer(_hif8_entries).attach()
HIF8_INFO = {
    "distinct_finite_values": len(_hif8_entries),
    "max_finite": max(v for v, _ in _hif8_entries),
    "min_positive": min(v for v, _ in _hif8_entries if v > 0),
    "zero_pattern": 0x00, "nan_pattern": 0x80,
    "pos_inf_pattern": 0x6F, "neg_inf_pattern": 0xEF,
}

# ------------------------------------------------------- bf16 stochastic

BF16_MAX = (2.0 - 2.0 ** -7) * 2.0 ** 127


def bf16_neighbors(x):
    """(lo, hi): the two bf16 grid values bracketing finite x (lo <= x
    <= hi), computed on the float64 value directly (no float32 detour,
    so no double rounding). lo == hi iff x is exactly a bf16 value."""
    ax = abs(x)
    if ax == 0.0:
        return 0.0, 0.0
    mf, me = math.frexp(ax)  # ax = mf * 2**me, 0.5 <= mf < 1
    unbiased = me - 1
    if unbiased >= -126:
        step = 2.0 ** (unbiased - 7)
    else:  # bf16 subnormal grid
        step = 2.0 ** (-126 - 7)
    lo_mag = math.floor(ax / step) * step
    if lo_mag == ax:
        return float(x), float(x)
    hi_mag = lo_mag + step
    if x > 0:
        return lo_mag, hi_mag
    return -hi_mag, -lo_mag


def bf16_stochastic_quantize(values, seed):
    """Stochastic-rounding bf16 quantization of a sequence. One RNG draw
    per inexact non-zero value, in input order; exact values, zero, inf
    and nan pass through with no draw. Deterministic for a given seed."""
    rng = random.Random(seed)
    out = []
    saturated = 0
    for v in values:
        x = float(v)
        if not math.isfinite(x) or x == 0.0:
            out.append(x)
            continue
        lo, hi = bf16_neighbors(x)
        if lo == hi:
            out.append(lo)
            continue
        p_up = (x - lo) / (hi - lo)
        r = hi if rng.random() < p_up else lo
        if math.isinf(r):
            saturated += 1
            r = math.copysign(BF16_MAX, x)
        out.append(r)
    return out, {"rng_seed": seed, "saturated_to_bf16_max": saturated}
