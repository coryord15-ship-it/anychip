#!/usr/bin/env python3
"""Posit / linear-takum / log-format references — AnyChip battery
Layer 0 extension for the Layer 2 shared accuracy session
(posit + log + takum, QUEUE.md Layer 2 added leg).

Definitions (stated here; the definition is part of the record):

POSIT (Standard posit arithmetic, de Dinechin et al. / Posit
Working Group): n bits, es exponent bits. Pattern 0 = zero,
pattern 10..0 = NaR. Otherwise the sign is applied by two's-
complement negation of the whole pattern (codes are monotonic
as two's-complement integers). For a positive pattern: regime =
run of identical bits after the sign bit (run of L ones ->
k = L-1; run of L zeros -> k = -L; an unterminated run consumes
the rest of the word), then up to es exponent bits (unsigned,
zero-padded at the word end), then the fraction bits.
value = useed^k * 2^e * (1 + f), useed = 2^(2^es).
maxpos = useed^(n-2), minpos = useed^-(n-2). Encode is RNE over
the exact magnitude ladder, ties to the even code.

LINEAR TAKUM (Hunhold 2024, arXiv:2404.18603, Definition 2 as
restated in the takum codec paper arXiv:2408.10594): n >= 12
bits (the session also grades n = 8 via the codec paper's
zero-pad parse: the pattern is left-aligned into 12 bits, i.e.
missing low bits read as zero). Fields MSB->LSB: sign S (1),
direction D (1), regime R (3), characteristic C (r bits),
mantissa M (p = n-5-r bits), where
  r = uint(~R) if D == 0 else uint(R)          (r in 0..7)
  c = -2^(r+1) + 1 + uint(C)  if D == 0        (c in -255..-1)
  c =  2^r - 1 + uint(C)      if D == 1        (c in 0..254)
value = (-1)^S * 2^c * (1 + uint(M)/2^p).
Pattern 0 = zero; pattern 10..0 = NaR; negatives by two's-
complement negation (monotonic integer order, as posits).
Sanity anchors: 1.0 is S=0,D=1,R=000,M=0 (0x4000 at n=16);
the all-zero pattern would parse to c=-255, M=0 but is zero by
definition, so minpos (code 1) is 2^-255 * (1 + 2^-(n-12)).

LOG FORMATS (battery parameterization — the roster never fixed
one; stated here so the grade is reproducible): sign + unsigned
log index i, value = (-1)^s * 2^((i - B)/S). Code i = 0 is
reserved for zero (both signs decode to 0).
  LOG8: 8 bits, S = 8 steps/octave, B = 64 -> 2^-7.875 .. 2^7.875
  LOG4: 4 bits, S = 2 steps/octave, B = 4  -> 2^-1.5 .. 2^1.5
Decode values are irrational (fractional powers of 2), so the
log reference is a float64 LUT: reference error ~1e-16, five-plus
orders below the formats' own grade scale. Posit and takum
values are dyadic rationals and are Fraction-exact here.
"""
import bisect
from fractions import Fraction


class _Ladder:
    """Shared RNE-over-the-ladder encode for monotonic formats."""
    def _build(self):
        mags = []  # [(Fraction value, positive code)] ascending
        for code in range(1, 1 << (self.nbits - 1)):
            k, v = self._decode_positive(code)
            if k == 'finite':
                mags.append((v, code))
        mags.sort()
        # monotonic formats: ladder order must equal code order
        assert [c for _, c in mags] == sorted(c for _, c in mags), self.name
        self._mags = mags
        self._vals = [v for v, _ in mags]

    def max_finite(self):
        return self._mags[-1][0]

    def min_positive(self):
        return self._mags[0][0]

    def decode(self, code):
        if code == 0:
            return ('finite', Fraction(0))
        if code == (1 << (self.nbits - 1)):
            return ('nar', None)
        if code >> (self.nbits - 1):
            neg = (-code) % (1 << self.nbits)
            k, v = self._decode_positive(neg)
            return (k, -v if v is not None else None)
        return self._decode_positive(code)

    def encode(self, x):
        """Fraction/float/int -> (code, kind); RNE, saturate at
        maxpos (posit/takum have no Inf; NaN input is a caller
        error -- the W36 rule: never silently erase a NaN)."""
        if isinstance(x, float):
            if x != x:
                raise ValueError(f"{self.name}: NaN input has no code "
                                 "(NaR is not a NaN encoding)")
            if x in (float('inf'), float('-inf')):
                x = Fraction(10) ** 400 * (1 if x > 0 else -1)
            else:
                x = Fraction(x)
        if x == 0:
            return 0, 'finite'
        sign = x < 0
        ax = -x if sign else x
        vals = self._vals
        i = bisect.bisect_left(vals, ax)
        if i < len(vals) and vals[i] == ax:
            code = self._mags[i][1]
        elif i == 0:
            # below minpos: RNE between 0 and minpos, tie -> 0 (even)
            code = self._mags[0][1] if ax * 2 > vals[0] else 0
            if code == 0:
                return 0, 'finite'
        elif i == len(vals):
            code = self._mags[-1][1]  # saturate
        else:
            lo_v, lo_c = self._mags[i - 1]
            hi_v, hi_c = self._mags[i]
            d_lo, d_hi = ax - lo_v, hi_v - ax
            if d_lo < d_hi:
                code = lo_c
            elif d_hi < d_lo:
                code = hi_c
            else:
                code = lo_c if (lo_c & 1) == 0 else hi_c
        if sign:
            code = (-code) % (1 << self.nbits)
        return code, 'finite'


class Posit(_Ladder):
    def __init__(self, nbits, es):
        self.name = f'POSIT{nbits}es{es}'
        self.nbits, self.es = nbits, es
        self.useed = Fraction(2) ** (2 ** es)
        self._build()

    def _decode_positive(self, code):
        bits = [(code >> (self.nbits - 2 - i)) & 1
                for i in range(self.nbits - 1)]
        rb = bits[0]
        run = 0
        while run < len(bits) and bits[run] == rb:
            run += 1
        k = (run - 1) if rb == 1 else -run
        pos = run + 1  # skip the terminating bit if present
        if pos > len(bits):
            pos = len(bits)
        e = 0
        for j in range(self.es):
            e <<= 1
            if pos + j < len(bits):
                e |= bits[pos + j]
        pos += self.es
        frac = Fraction(0)
        for j in range(pos, len(bits)):
            frac = frac * 2 + bits[j]
        frac /= Fraction(2) ** max(0, len(bits) - pos)
        v = (self.useed ** k) * (Fraction(2) ** e) * (1 + frac)
        return ('finite', v)


class Takum(_Ladder):
    def __init__(self, nbits):
        assert nbits >= 8
        self.name = f'TAKUM{nbits}'
        self.nbits = nbits
        self._build()

    def _decode_positive(self, code):
        # zero-pad parse (codec paper sec. IV-A): left-align into
        # at least 12 bits; fields parse identically.
        n = max(self.nbits, 12)
        w = code << (n - self.nbits)
        S = (w >> (n - 1)) & 1
        assert S == 0
        D = (w >> (n - 2)) & 1
        R = (w >> (n - 5)) & 7
        r = ((~R) & 7) if D == 0 else R
        C = (w >> (n - 5 - r)) & ((1 << r) - 1) if r else 0
        p = n - 5 - r
        M = w & ((1 << p) - 1)
        c = (-(2 ** (r + 1)) + 1 + C) if D == 0 else (2 ** r - 1 + C)
        v = Fraction(2) ** c * (1 + Fraction(M, 2 ** p))
        return ('finite', v)


class LogFormat:
    """float64 LUT reference (values irrational; see header)."""
    def __init__(self, name, nbits, steps_per_octave, bias_index):
        self.name, self.nbits = name, nbits
        self.spo, self.B = steps_per_octave, bias_index
        self.nmag = 1 << (nbits - 1)

    def decode_float(self, code):
        sign = -1.0 if code >> (self.nbits - 1) else 1.0
        i = code & (self.nmag - 1)
        if i == 0:
            return 0.0
        return sign * 2.0 ** ((i - self.B) / self.spo)

    def magnitudes(self):
        return [2.0 ** ((i - self.B) / self.spo)
                for i in range(1, self.nmag)]

    def encode_float(self, x):
        """RNE in log space (an LNS rounds in its own domain: the
        nearest code by log-distance, ties to the even code).
        Below the geometric midpoint between minpos and the next
        rung down, the value flushes to the zero code."""
        import math
        if x != x:
            raise ValueError(f"{self.name}: NaN input has no code")
        if x == 0:
            return 0
        sign_bit = (1 << (self.nbits - 1)) if x < 0 else 0
        ax = abs(x)
        mags = self.magnitudes()
        if ax < mags[0] / (2.0 ** (0.5 / self.spo)):
            return 0
        la = math.log2(ax)
        pos = la * self.spo + self.B
        lo = max(1, min(self.nmag - 1, int(math.floor(pos))))
        hi = min(self.nmag - 1, lo + 1)
        cands = sorted((abs(la - math.log2(mags[c - 1])), c)
                       for c in {lo, hi})
        if len(cands) == 2 and abs(cands[0][0] - cands[1][0]) < 1e-12:
            code = cands[0][1] if (cands[0][1] & 1) == 0 else cands[1][1]
        else:
            code = cands[0][1]
        return sign_bit | code


POSITS = {f'POSIT{n}es{es}': Posit(n, es)
          for n, es in ((8, 0), (8, 1), (8, 2), (16, 1), (16, 2))}
TAKUMS = {f'TAKUM{n}': Takum(n) for n in (8, 12, 16)}
LOGS = {'LOG8': LogFormat('LOG8', 8, 8, 64),
        'LOG4': LogFormat('LOG4', 4, 2, 4)}
