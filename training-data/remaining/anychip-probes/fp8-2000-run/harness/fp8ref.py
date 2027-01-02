#!/usr/bin/env python3
"""Bit-exact FP8 reference for the FP8 2000-ideas campaign (FMT tranche A).

All format values are Fractions, so every census / spacing / rounding verdict
is exact arithmetic, not floating-point approximation.

Variants (conventions stated in CAMPAIGN-LOG.md):
  E4M3-STD : bias 7, Inf at E=15/M=0, NaN at E=15/M!=0, max finite 240 (FP8-paper variant)
  E4M3FN   : bias 7, no Inf, NaN only at S.1111.111, max finite 448 (OCP variant, what gfx1201 implements)
  E5M2     : bias 15, IEEE-style specials, max finite 57344
"""
from fractions import Fraction

class FP8:
    def __init__(self, name, ebits, mbits, bias, specials):
        assert specials in ('ieee', 'fn')
        self.name, self.ebits, self.mbits, self.bias, self.specials = name, ebits, mbits, bias, specials
        self.emax_field = (1 << ebits) - 1

    # ---- decode ----
    def decode(self, code):
        """-> (kind, value) kind in {'finite','inf','nan'}; value is a Fraction for finite, else None."""
        sign = -1 if (code >> 7) & 1 else 1
        e = (code >> self.mbits) & self.emax_field
        m = code & ((1 << self.mbits) - 1)
        if e == self.emax_field:
            if self.specials == 'ieee':
                if m == 0:
                    return ('inf', None)
                return ('nan', None)
            else:  # fn
                if m == (1 << self.mbits) - 1:
                    return ('nan', None)
                # fn: E=all-ones with other mantissas are normal numbers
                val = Fraction((1 << self.mbits) + m, 1 << self.mbits) * Fraction(2) ** (e - self.bias)
                return ('finite', sign * val)
        if e == 0:
            val = Fraction(m, 1 << self.mbits) * Fraction(2) ** (1 - self.bias)
        else:
            val = Fraction((1 << self.mbits) + m, 1 << self.mbits) * Fraction(2) ** (e - self.bias)
        return ('finite', sign * val)

    def is_nan_pattern(self, code):
        e = (code >> self.mbits) & self.emax_field
        m = code & ((1 << self.mbits) - 1)
        if e != self.emax_field:
            return False
        if self.specials == 'ieee':
            return m != 0
        return m == (1 << self.mbits) - 1

    def is_inf_pattern(self, code):
        e = (code >> self.mbits) & self.emax_field
        m = code & ((1 << self.mbits) - 1)
        return self.specials == 'ieee' and e == self.emax_field and m == 0

    def finite_codes(self):
        return [c for c in range(256) if self.decode(c)[0] == 'finite']

    def positive_magnitudes(self):
        """Sorted list of distinct finite magnitudes >= 0 (Fractions), one per code with sign bit 0."""
        if getattr(self, '_pm_cache', None) is None:
            mags = []
            for c in range(128):
                k, v = self.decode(c)
                if k == 'finite':
                    mags.append((c, v))
            self._pm_cache = mags  # ascending by construction of sign-magnitude
        return self._pm_cache

    def max_finite(self):
        return max(v for _, v in self.positive_magnitudes())

    def min_subnormal(self):
        mags = [v for _, v in self.positive_magnitudes() if v > 0]
        return min(mags)

    def smallest_normal(self):
        e1 = [v for c, v in self.positive_magnitudes()
              if ((c >> self.mbits) & self.emax_field) == 1 and (c & ((1 << self.mbits) - 1)) == 0]
        return e1[0]

    # ---- quantize (round-to-nearest-even over finite magnitudes) ----
    def quantize_mag(self, x):
        """x: Fraction >= 0. Returns (code_with_sign0, kind) where kind is
        'finite' or 'inf' (overflow, ieee only). FN saturates to max finite."""
        mags = self.positive_magnitudes()
        vals = [v for _, v in mags]
        if x <= vals[0]:
            return (mags[0][0], 'finite')
        # bracket
        import bisect
        i = bisect.bisect_left(vals, x)
        if i < len(vals) and vals[i] == x:
            return (mags[i][0], 'finite')
        if i >= len(vals):
            # above max finite
            top = vals[-1]
            step = top - vals[-2]
            mid = top + step / 2
            if x < mid:
                return (mags[-1][0], 'finite')
            if x == mid:
                # tie: even mantissa wins; top code mantissa parity decides
                top_m = mags[-1][0] & ((1 << self.mbits) - 1)
                if top_m % 2 == 0:
                    return (mags[-1][0], 'finite')
                return (mags[-1][0], 'overflow-tie')
            # strictly above midpoint
            if self.specials == 'ieee':
                return (0x7C if self.mbits == 3 else 0x7C, 'inf') if False else (self._inf_code(), 'inf')
            return (mags[-1][0], 'finite')  # fn saturates
        lo_c, lo_v = mags[i - 1]
        hi_c, hi_v = mags[i]
        d_lo, d_hi = x - lo_v, hi_v - x
        if d_lo < d_hi:
            return (lo_c, 'finite')
        if d_hi < d_lo:
            return (hi_c, 'finite')
        # tie -> even mantissa
        lo_m = lo_c & ((1 << self.mbits) - 1)
        return (lo_c, 'finite') if lo_m % 2 == 0 else (hi_c, 'finite')

    def _inf_code(self):
        return self.emax_field << self.mbits

    def quantize(self, x):
        """x: Fraction (signed). Returns code int (may be inf pattern on overflow for ieee)."""
        if x == 0:
            return 0
        sign_bit = 0x80 if x < 0 else 0
        code, kind = self.quantize_mag(abs(x))
        if kind == 'inf':
            return sign_bit | self._inf_code()
        return sign_bit | code

    def quantize_float(self, xf):
        return self.quantize(Fraction(xf))

E4M3_STD = FP8('E4M3-STD', 4, 3, 7, 'ieee')
E4M3FN = FP8('E4M3FN', 4, 3, 7, 'fn')
E5M2 = FP8('E5M2', 5, 2, 15, 'ieee')
FORMATS = [E4M3_STD, E4M3FN, E5M2]

if __name__ == '__main__':
    for f in FORMATS:
        fc = f.finite_codes()
        print(f.name, 'finite codes:', len(fc), 'max:', float(f.max_finite()),
              'min subnormal:', float(f.min_subnormal()), 'smallest normal:', float(f.smallest_normal()))
