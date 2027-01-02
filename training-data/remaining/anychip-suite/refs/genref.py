#!/usr/bin/env python3
"""Parameterized exact float reference — AnyChip battery Layer 0.

fp8ref-pattern (fp8-2000-run/harness/fp8ref.py): every value is a
Fraction, so decode/encode verdicts are exact arithmetic. One class
covers every odd split on the roster: FP8 FNUZ pair, FP6 pair, FP4
E2M1/E1M2, and the prior-run splits E1M6/E2M5/E3M4/E6M1/E2M3-6bit.

Specials modes (the format definition is part of the record):
  'ieee'  : top exponent row reserved; m==0 -> Inf, m!=0 -> NaN.
  'fn'    : no Inf; top row is finite except the all-ones-mantissa
            pattern, which is NaN (OCP FN, e.g. E4M3FN).
  'fnuz'  : no Inf; single zero at 0x00 only; NaN at the
            negative-zero pattern 0x80 (lane-verified session 2:
            the torch cast lane produces 0x80 for NaN-out and
            reads 0x80 back as NaN) and at 0xFF (spec pattern).
            +0x7F is the largest finite. (Session-2 correction:
            the first cut of this file read 0x80 as zero.)
  'sat'   : no Inf/NaN at all; overflow saturates to max finite
            (log/posit-style storage codecs use this class).

Encode is round-to-nearest-even with clamp-before-cast: a finite
input above the format's top midpoint saturates (sat/fnuz) or goes
to Inf (ieee) / max-finite-with-NaN-only-at-pattern (fn: values past
max finite encode to max finite; NaN is produced only from NaN
input). NaN input encodes to the format's canonical NaN pattern
when one exists; for 'sat' formats NaN input is a caller error and
raises (the definition has no NaN -- the W36 rule: never silently
erase a NaN).
"""
from fractions import Fraction


class GenFloat:
    def __init__(self, name, ebits, mbits, bias=None, specials='ieee'):
        assert specials in ('ieee', 'fn', 'fnuz', 'sat')
        self.name, self.ebits, self.mbits = name, ebits, mbits
        self.bias = (2 ** (ebits - 1) - 1) if bias is None else bias
        self.specials = specials
        self.nbits = 1 + ebits + mbits
        self.emax_field = (1 << ebits) - 1
        self.mmask = (1 << mbits) - 1

    # ---------- decode ----------
    def decode(self, code):
        """-> (kind, value); kind in {'finite','inf','nan'}; value a
        Fraction for finite, else None."""
        sign = -1 if (code >> (self.ebits + self.mbits)) & 1 else 1
        e = (code >> self.mbits) & self.emax_field
        m = code & self.mmask
        if self.specials == 'fnuz':
            # single zero: only the all-zero pattern (0x00) is zero
            if sign > 0 and e == 0 and m == 0:
                return ('finite', Fraction(0))
            # NaN at the negative-zero pattern (0x80 at 8 bits,
            # lane-verified session 2) and at sign=1, e=all-ones,
            # m=all-ones (0xFF, spec pattern)
            if sign < 0 and ((e == 0 and m == 0)
                             or (e == self.emax_field and m == self.mmask)):
                return ('nan', None)
            # all other top-row patterns are finite (incl. +0x7F)
        elif e == self.emax_field:
            if self.specials == 'ieee':
                return ('inf', None) if m == 0 else ('nan', None)
            if self.specials == 'fn':
                if m == self.mmask:
                    return ('nan', None)
                val = Fraction((1 << self.mbits) + m, 1 << self.mbits) \
                    * Fraction(2) ** (e - self.bias)
                return ('finite', sign * val)
            # 'sat': top row is ordinary finite
        if e == 0:
            val = Fraction(m, 1 << self.mbits) * Fraction(2) ** (1 - self.bias)
        else:
            val = Fraction((1 << self.mbits) + m, 1 << self.mbits) \
                * Fraction(2) ** (e - self.bias)
        return ('finite', sign * val)

    def is_nan_pattern(self, code):
        sign = -1 if (code >> (self.ebits + self.mbits)) & 1 else 1
        e = (code >> self.mbits) & self.emax_field
        m = code & self.mmask
        if self.specials == 'ieee':
            return e == self.emax_field and m != 0
        if self.specials == 'fn':
            return e == self.emax_field and m == self.mmask
        if self.specials == 'fnuz':
            return sign < 0 and ((e == 0 and m == 0)
                                 or (e == self.emax_field and m == self.mmask))
        return False

    def is_inf_pattern(self, code):
        e = (code >> self.mbits) & self.emax_field
        m = code & self.mmask
        return self.specials == 'ieee' and e == self.emax_field and m == 0

    def finite_codes(self):
        return [c for c in range(1 << self.nbits)
                if self.decode(c)[0] == 'finite']

    def positive_magnitudes(self):
        """Sorted [(Fraction value, code)] for sign=0 finite codes."""
        out = []
        for c in range(1 << (self.nbits - 1)):
            k, v = self.decode(c)
            if k == 'finite':
                out.append((v, c))
        out.sort()
        return out

    def max_finite(self):
        return self.positive_magnitudes()[-1][0]

    def min_positive(self):
        mags = [v for v, _ in self.positive_magnitudes() if v > 0]
        return min(mags)

    # ---------- encode ----------
    def encode(self, x):
        """Fraction/float/int -> code, RNE, clamp-before-cast.
        Returns (code, kind) with kind in {'finite','inf','nan'}."""
        if isinstance(x, float):
            if x != x:
                return self._nan_code(), 'nan'
            if x in (float('inf'), float('-inf')):
                return self._inf_or_sat(x), \
                    'inf' if self.specials == 'ieee' else 'finite'
            x = Fraction(x)
        if x == 0:
            return (1 << (self.ebits + self.mbits)) if x < 0 else 0, 'finite'
        sign_bit = 0
        if x < 0:
            sign_bit = 1 << (self.ebits + self.mbits)
            x = -x
        mags = self.positive_magnitudes()
        maxf = mags[-1][0]
        # overflow handling above the top midpoint
        if len(mags) >= 2:
            top_step = mags[-1][0] - mags[-2][0]
        else:
            top_step = mags[-1][0]
        top_mid = maxf + top_step / 2
        if self.specials == 'fnuz' and x >= top_mid:
            # FNUZ ladder rule (lane-verified, battery sessions
            # 2-3): the next rung above max finite is the NaN
            # code 0x80 -- at and above the top midpoint a finite
            # input NaN-outs, signlessly. (Session-5 correction:
            # this encoder previously clamped here.)
            return (1 << (self.ebits + self.mbits)), 'nan'
        if x > top_mid or (x == top_mid and self.specials == 'ieee'):
            # RNE at the top midpoint goes to Inf where Inf exists;
            # otherwise the value clamps to max finite (ties-to-even
            # at the boundary also lands on max finite for fn/sat
            # because the would-be next code is the NaN pattern or
            # does not exist).
            if self.specials == 'ieee':
                return sign_bit | (self.emax_field << self.mbits), 'inf'
            return sign_bit | mags[-1][1], 'finite'
        if x == top_mid:
            return sign_bit | mags[-1][1], 'finite'
        # binary search the bracketing magnitudes, RNE between them
        import bisect
        vals = [v for v, _ in mags]
        i = bisect.bisect_left(vals, x)
        if i < len(vals) and vals[i] == x:
            chosen = mags[i][1]
        elif i == len(vals):
            # above max finite but below the top midpoint: rounds
            # to (saturates at) max finite
            chosen = mags[-1][1]
        else:
            if i == 0:
                lo_v, lo_c = Fraction(0), 0
                hi_v, hi_c = mags[0]
            else:
                lo_v, lo_c = mags[i - 1]
                hi_v, hi_c = mags[i]
            d_lo, d_hi = x - lo_v, hi_v - x
            if d_lo < d_hi:
                chosen = lo_c
            elif d_hi < d_lo:
                chosen = hi_c
            else:
                # exact tie: choose the code whose mantissa LSB is even
                chosen = lo_c if (lo_c & 1) == 0 else hi_c
        if chosen == 0 and self.specials == 'fnuz':
            # FNUZ has a single zero at 0x00; the sign-bit pattern
            # is NaN there, never a negative zero. (Session-5
            # correction: negative underflow-to-zero previously
            # emitted the NaN pattern 0x80.)
            return 0, 'finite'
        return sign_bit | chosen, 'finite'

    def _nan_code(self):
        if self.specials == 'ieee':
            return (self.emax_field << self.mbits) | (1 << (self.mbits - 1)) \
                if self.mbits >= 1 else (self.emax_field << self.mbits)
        if self.specials == 'fn':
            return (self.emax_field << self.mbits) | self.mmask
        if self.specials == 'fnuz':
            # the measured lane's NaN-out code is the negative-zero
            # pattern (0x80 at 8 bits) — session 2
            return 1 << (self.ebits + self.mbits)
        raise ValueError(f"{self.name}: 'sat' format has no NaN pattern; "
                         "refusing to silently erase a NaN (W36 rule)")

    def _inf_or_sat(self, x):
        if self.specials == 'ieee':
            sb = (1 << (self.ebits + self.mbits)) if x < 0 else 0
            return sb | (self.emax_field << self.mbits)
        if self.specials == 'fnuz':
            # Inf input NaN-outs on the FNUZ lane (sessions 2-3)
            return 1 << (self.ebits + self.mbits)
        mags = self.positive_magnitudes()
        sb = (1 << (self.ebits + self.mbits)) if x < 0 else 0
        return sb | mags[-1][1]


# Roster instances (bias = 2^(E-1)-1 unless the record states otherwise)
FORMATS = {
    'E4M3FN':  GenFloat('E4M3FN', 4, 3, specials='fn'),
    'E4M3STD': GenFloat('E4M3STD', 4, 3, specials='ieee'),
    'E5M2':    GenFloat('E5M2', 5, 2, specials='ieee'),
    'E4M3FNUZ': GenFloat('E4M3FNUZ', 4, 3, bias=8, specials='fnuz'),
    'E5M2FNUZ': GenFloat('E5M2FNUZ', 5, 2, bias=16, specials='fnuz'),
    'E3M2':    GenFloat('E3M2', 3, 2, specials='ieee'),   # FP6
    'E2M3':    GenFloat('E2M3', 2, 3, specials='ieee'),   # FP6 (literal 6-bit)
    # FP4 pair follow the house record (vulkan_batchA/fmtquant.py,
    # verbatim from the repo format_simulator): E2M1 top_field
    # 'full' + overflow clamp -> no specials at all ('sat' here);
    # E1M2 bias 0, and the packed decoder treats its top field
    # numerically (the documented wart) -> all 16 codes finite,
    # values {0,.5,1,1.5,2,2.5,3,3.5} ('sat' here). Recorded
    # deviation: the scalar simulator sends E1M2 overflow to Inf
    # and excludes those values from its statistics; the packed
    # reference has no Inf code, so encode clamps instead.
    'E2M1':    GenFloat('E2M1', 2, 1, specials='sat'),    # FP4
    'E1M2':    GenFloat('E1M2', 1, 2, bias=0, specials='sat'),  # FP4
    'E1M6':    GenFloat('E1M6', 1, 6, bias=0, specials='ieee'),
    'E2M5':    GenFloat('E2M5', 2, 5, specials='ieee'),
    'E3M4':    GenFloat('E3M4', 3, 4, specials='ieee'),
    'E6M1':    GenFloat('E6M1', 6, 1, specials='ieee'),
}
