#!/usr/bin/env python3
"""Layer 0 reference self-checks. A reference that has not passed
these does not grade anything (GRID-RULES: definition-exact,
self-checked before use). Run: python3 selfcheck.py -> prints PASS
lines + a JSON summary; exit != 0 on any failure."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser(
    '~/workspace/anychip-probes/fp8-2000-run/harness'))
from fractions import Fraction
from genref import GenFloat, FORMATS
from blockref import E8M0, mx_quantize_block, nvfp4_quantize_block
from intref import INTS, ternary_quantize, ternary_dequantize, binary_quantize
import fp8ref

fails = []
def check(name, cond, detail=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f' — {detail}' if detail and not cond else ''))
    if not cond:
        fails.append((name, detail))

# ---- 1. genref vs the campaign's fp8ref on the three shared formats ----
shared = {'E4M3STD': fp8ref.FP8('E4M3-STD', 4, 3, 7, 'ieee'),
          'E4M3FN': fp8ref.FP8('E4M3FN', 4, 3, 7, 'fn'),
          'E5M2': fp8ref.FP8('E5M2', 5, 2, 15, 'ieee')}
for nm, ref in shared.items():
    g = FORMATS[nm]
    ok = all(g.decode(c) == ref.decode(c) for c in range(256))
    check(f'{nm} decode == fp8ref (all 256 codes)', ok)
    # encode agreement on an exact-value sweep (fp8ref.quantize takes Fraction)
    sweep = [Fraction(k, 7) for k in range(-400, 401)] + \
            [Fraction(2) ** k for k in range(-20, 10)] + \
            [Fraction(0), Fraction(448), Fraction(57344), Fraction(10) ** 6]
    bad = []
    for x in sweep:
        gc, gk = g.encode(x)
        rc = ref.quantize(x)
        rk, rv = ref.decode(rc)
        gk2, gv = g.decode(gc)
        if rk != gk2 or (rk == 'finite' and rv != gv):
            bad.append((x, gc, rc))
    check(f'{nm} encode == fp8ref on sweep', not bad, str(bad[:3]))

# ---- 2. FNUZ semantics (bias+1; single zero at 0x00; NaN at 0x80
# (lane-verified session 2) and at 0xFF (spec pattern)) ----
f = FORMATS['E4M3FNUZ']
check('E4M3FNUZ max finite == 240', f.max_finite() == 240)
check('E4M3FNUZ 0x7F decodes 240', f.decode(0x7F) == ('finite', Fraction(240)))
check('E4M3FNUZ 0xFF is NaN', f.decode(0xFF)[0] == 'nan')
check('E4M3FNUZ 0x80 is NaN (negative-zero pattern, session 2)',
      f.decode(0x80)[0] == 'nan')
check('E4M3FNUZ 0x00 is the only zero',
      f.decode(0x00) == ('finite', Fraction(0)))
check('E4M3FNUZ NaN input encodes to 0x80 (lane NaN-out code)',
      f.encode(float('nan'))[0] == 0x80)
check('E4M3FNUZ negative underflow-to-zero encodes 0x00, never 0x80 '
      '(session-5 correction)',
      f.encode(Fraction(-1, 10 ** 30)) == (0, 'finite'))
check('E4M3FNUZ finite at/above top midpoint 248 NaN-outs to 0x80 '
      '(session-5 correction)',
      f.encode(Fraction(248)) == (0x80, 'nan')
      and f.encode(Fraction(-300)) == (0x80, 'nan')
      and f.encode(Fraction(247)) == (0x7F, 'finite'))
check('E4M3FNUZ Inf input encodes to 0x80',
      f.encode(float('inf'))[0] == 0x80
      and f.encode(float('-inf'))[0] == 0x80)
check('E4M3FNUZ min positive == 2^-10', f.min_positive() == Fraction(2) ** -10)
check('E4M3FNUZ no Inf patterns', not any(f.is_inf_pattern(c) for c in range(256)))
f5 = FORMATS['E5M2FNUZ']
check('E5M2FNUZ max finite == 57344', f5.max_finite() == 57344)
check('E5M2FNUZ 0xFF is NaN, 0xFE finite, 0x80 NaN',
      f5.decode(0xFF)[0] == 'nan' and f5.decode(0xFE)[0] == 'finite'
      and f5.decode(0x80)[0] == 'nan')

# ---- 3. FP4/FP6 enumerations against the known OCP value sets ----
e2m1 = sorted(v for v, _ in FORMATS['E2M1'].positive_magnitudes())
check('E2M1 magnitudes == OCP set',
      e2m1 == [Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2),
               Fraction(2), Fraction(3), Fraction(4), Fraction(6)], str(e2m1))
e1m2 = sorted(v for v, _ in FORMATS['E1M2'].positive_magnitudes())
check('E1M2 magnitudes == house packed set',
      e1m2 == [Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2),
               Fraction(2), Fraction(5, 2), Fraction(3), Fraction(7, 2)],
      str(e1m2))
# cross-check both FP4 decoders against the house fmtquant tables
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/vulkan_batchA'))
import fmtquant
for nm, key in (('E2M1', 'fp4_e2m1'), ('E1M2', 'fp4_e1m2')):
    g = FORMATS[nm]
    ok = True
    for c in range(16):
        hv = fmtquant._decode_pattern_packed(fmtquant.FORMATS[key], c)
        k, v = g.decode(c)
        if k != 'finite' or v != Fraction(hv):
            ok = False
    check(f'{nm} decode == fmtquant packed table (all 16 codes)', ok)
# FP6 pair: house convention is the splits ladder's (ieee specials,
# standard bias); E2M3's smallest subnormal 0.125 is a splits-record fact
check('E3M2 (FP6) max == 14 (ieee, bias 3)', FORMATS['E3M2'].max_finite() == 14)
check('E2M3 (FP6) max == 3.75, min subnormal == 0.125 (splits record)',
      FORMATS['E2M3'].max_finite() == Fraction(15, 4)
      and FORMATS['E2M3'].min_positive() == Fraction(1, 8))
# odd splits: cross-check grades vs the splits ladder's anchor facts
check('E2M5 smallest subnormal step == 2^-5 (ladder degeneracy note)',
      FORMATS['E2M5'].min_positive() == Fraction(2) ** -5)
check('E1M6: only subnormals survive (splits record), max == 63/32',
      FORMATS['E1M6'].max_finite() == Fraction(63, 32))

# ---- 4. encode/decode roundtrip on every roster format ----
for nm, g in FORMATS.items():
    ok = True
    for c in g.finite_codes():
        k, v = g.decode(c)
        c2, _ = g.encode(v)
        if g.decode(c2) != (k, v):
            ok = False
    check(f'{nm} finite codes roundtrip exactly', ok)
    n_nan = sum(1 for c in range(1 << g.nbits) if g.is_nan_pattern(c))
    n_inf = sum(1 for c in range(1 << g.nbits) if g.is_inf_pattern(c))
    print(f'     {nm}: {len(g.finite_codes())} finite / {n_nan} NaN / {n_inf} Inf patterns')

# ---- 5. E8M0 + MX + NVFP4 ----
ok = all(E8M0.decode(E8M0.encode(Fraction(2) ** k)[0]) == ('finite', Fraction(2) ** k)
         for k in range(-127, 127))
check('E8M0 all powers roundtrip', ok)
check('E8M0 0xFF is NaN', E8M0.decode(0xFF)[0] == 'nan')
vals = [Fraction(k - 16, 10) for k in range(32)]
sc, codes, deq = mx_quantize_block(vals, FORMATS['E4M3FN'])
err = max(abs(a - b) for a, b in zip(vals, deq))
check('MXFP8 block32 quantize/dequantize bounded', err <= Fraction(1, 10), str(float(err)))
sc, codes, deq = nvfp4_quantize_block([Fraction(k - 8, 4) for k in range(16)], Fraction(1))
err = max(abs(a - b) for a, b in zip([Fraction(k - 8, 4) for k in range(16)], deq))
check('NVFP4 block16 quantize/dequantize bounded', err <= Fraction(1, 2), str(float(err)))

# ---- 6. integers / ternary / binary ----
i8 = INTS['INT8']
check('INT8 saturate 200 -> 127', i8.quantize(Fraction(200), Fraction(1), 'saturate') == 127)
check('INT8 wrap 200 -> -56', i8.quantize(Fraction(200), Fraction(1), 'wrap') == -56)
check('INT4 range [-8,7]', INTS['INT4'].min == -8 and INTS['INT4'].max == 7)
check('INT8 RNE tie 2.5 -> 2, 3.5 -> 4',
      i8.quantize(Fraction(5, 2), Fraction(1)) == 2 and i8.quantize(Fraction(7, 2), Fraction(1)) == 4)
codes, amax = ternary_quantize([Fraction(-3), Fraction(1, 10), Fraction(2)])
check('ternary codes', codes == [-1, 0, 1] and ternary_dequantize(codes, amax)[0] == -3)
check('binary zero -> +1 (stated rule)', binary_quantize([Fraction(0)]) == [1])

# ---- 7. posit / takum / log (Layer 2 shared accuracy session) ----
from positref import POSITS, TAKUMS, LOGS
p = POSITS['POSIT8es0']
check('POSIT8es0 maxpos == 64, minpos == 1/64',
      p.max_finite() == 64 and p.min_positive() == Fraction(1, 64))
check('POSIT8es0 0x40 == 1, 0x60 == 2, 0x20 == 1/2',
      p.decode(0x40) == ('finite', Fraction(1))
      and p.decode(0x60) == ('finite', Fraction(2))
      and p.decode(0x20) == ('finite', Fraction(1, 2)))
p = POSITS['POSIT8es1']
check('POSIT8es1 maxpos == 4096, 0x40 == 1',
      p.max_finite() == 4096 and p.decode(0x40) == ('finite', Fraction(1)))
p = POSITS['POSIT16es1']
check('POSIT16es1 maxpos == 2^28, 0x4000 == 1',
      p.max_finite() == Fraction(2) ** 28
      and p.decode(0x4000) == ('finite', Fraction(1)))
p = POSITS['POSIT16es2']
check('POSIT16es2 maxpos == 2^56',
      p.max_finite() == Fraction(2) ** 56)
for nm, f in POSITS.items():
    ok = True
    for c in range(1 << f.nbits):
        k, v = f.decode(c)
        if k == 'finite':
            c2, _ = f.encode(v)
            if f.decode(c2) != (k, v):
                ok = False
    check(f'{nm} finite codes roundtrip exactly', ok)
    check(f'{nm} zero/NaR patterns',
          f.decode(0) == ('finite', Fraction(0))
          and f.decode(1 << (f.nbits - 1))[0] == 'nar')
t = TAKUMS['TAKUM16']
check('TAKUM16 0x4000 == 1, 0x4800 == 2',
      t.decode(0x4000) == ('finite', Fraction(1))
      and t.decode(0x4800) == ('finite', Fraction(2)))
check('TAKUM16 minpos == 2^-255 * 17/16 (code 1)',
      t.min_positive() == Fraction(2) ** -255 * Fraction(17, 16))
check('TAKUM16 maxpos == 2^254 * 31/16',
      t.max_finite() == Fraction(2) ** 254 * Fraction(31, 16))
check('TAKUM12 1.0 at 0x400', TAKUMS['TAKUM12'].decode(0x400) == ('finite', Fraction(1)))
check('TAKUM8 1.0 at 0x40 (zero-pad parse)', TAKUMS['TAKUM8'].decode(0x40) == ('finite', Fraction(1)))
for nm, f in TAKUMS.items():
    ok = True
    for c in range(1 << f.nbits):
        k, v = f.decode(c)
        if k == 'finite':
            c2, _ = f.encode(v)
            if f.decode(c2) != (k, v):
                ok = False
    check(f'{nm} finite codes roundtrip exactly', ok)
for nm, f in LOGS.items():
    mags = f.magnitudes()
    ok = all(f.decode_float(f.encode_float(v)) == v for v in mags[:4] + mags[-4:])
    ok = ok and f.decode_float(0) == 0.0 and f.encode_float(0.0) == 0
    check(f'{nm} representable values roundtrip (float64 LUT)', ok)

print(json.dumps({'fails': len(fails)}))
sys.exit(1 if fails else 0)
