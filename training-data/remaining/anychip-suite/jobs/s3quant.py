#!/usr/bin/env python3
"""Session-3 vectorized quantizers over the Layer 0 references.

Fast numpy paths whose tables and semantics come from refs/genref.py
(GenFloat) and refs/blockref.py (MX / NVFP4). Every fast path is
cross-checked against the exact Fraction reference in selfcheck()
before any grade is taken from it (the battery's rule: a fast path
is proven equal to the reference, or it is not used).
"""
import bisect
import numpy as np
from fractions import Fraction
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from genref import GenFloat, FORMATS
import blockref


def _tables(fmt: GenFloat):
    mags = fmt.positive_magnitudes()          # [(Fraction value, code)] sorted
    vals = np.array([float(v) for v, _ in mags], dtype=np.float64)
    codes = np.array([c for _, c in mags], dtype=np.int64)
    full = np.full(1 << fmt.nbits, np.nan, dtype=np.float64)
    for c in range(1 << fmt.nbits):
        k, v = fmt.decode(c)
        if k == 'finite':
            full[c] = float(v)
    return vals, codes, full


TABLES = {name: _tables(f) for name, f in FORMATS.items()}


def encode_vec(name, x):
    """Vectorized GenFloat.encode. Returns (codes int64, deq float64,
    kind int8: 0 finite, 1 inf, 2 nan). Mirrors genref semantics
    exactly, including the top-midpoint rules per specials mode and
    the code-parity tie rule."""
    fmt = FORMATS[name]
    vals, codes, _ = TABLES[name]
    x = np.asarray(x, dtype=np.float64)
    codes_out = np.zeros(x.shape, dtype=np.int64)
    deq = np.zeros(x.shape, dtype=np.float64)
    kind = np.zeros(x.shape, dtype=np.int8)
    sign_bit = 1 << (fmt.ebits + fmt.mbits)
    nan_mask = np.isnan(x)
    inf_mask = np.isinf(x)
    fin = ~(nan_mask | inf_mask)
    # NaN input
    if nan_mask.any():
        try:
            nc = fmt._nan_code()
        except ValueError:
            nc = None
        if nc is None:
            raise ValueError(f"{name}: NaN input to a no-NaN format (W36)")
        codes_out[nan_mask] = nc
        deq[nan_mask] = np.nan
        kind[nan_mask] = 2
    # Inf input
    if inf_mask.any():
        xi = x[inf_mask]
        c = fmt._inf_or_sat(1.0)  # positive template; sign applied below
        base = c & (sign_bit - 1) if False else c % sign_bit
        cc = np.where(xi < 0, base + sign_bit, base)
        codes_out[inf_mask] = cc
        if fmt.specials == 'ieee':
            deq[inf_mask] = xi
            kind[inf_mask] = 1
        else:
            deq[inf_mask] = np.where(xi < 0, -vals[-1], vals[-1])
    # finite
    xf = x[fin]
    ax = np.abs(xf)
    maxf = vals[-1]
    second = vals[-2] if len(vals) >= 2 else maxf
    top_mid = maxf + (maxf - second) / 2.0
    over = (ax > top_mid) | ((ax == top_mid) & (fmt.specials == 'ieee'))
    at_mid = (ax == top_mid) & ~over
    inr = ~(over | at_mid)
    cc = np.empty(xf.shape, dtype=np.int64)
    dd = np.empty(xf.shape, dtype=np.float64)
    kk = np.zeros(xf.shape, dtype=np.int8)
    if over.any():
        if fmt.specials == 'ieee':
            cc[over] = (fmt.emax_field << fmt.mbits)
            dd[over] = np.inf
            kk[over] = 1
        else:
            cc[over] = codes[-1]
            dd[over] = maxf
    if at_mid.any():
        cc[at_mid] = codes[-1]
        dd[at_mid] = maxf
    if inr.any():
        a = ax[inr]
        idx = np.searchsorted(vals, a, side='left')
        idxc = np.minimum(idx, len(vals) - 1)
        exact = (idx < len(vals)) & (vals[idxc] == a)
        lo_i = np.maximum(idx - 1, 0)
        hi_i = idxc
        d_lo = a - vals[lo_i]
        d_hi = vals[hi_i] - a
        # tie -> the code whose mantissa LSB is even (genref rule)
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & ((codes[lo_i] & 1) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        pick = np.where(exact, idxc, pick)
        cc[inr] = codes[pick]
        dd[inr] = vals[pick]
    neg = xf < 0
    cc = np.where(neg, cc + sign_bit, cc)
    dd = np.where(neg, -dd, dd)
    codes_out[fin] = cc
    deq[fin] = dd
    kind[fin] = kk
    return codes_out, deq, kind


def decode_vec(name, codes):
    _, _, full = TABLES[name]
    return full[np.asarray(codes, dtype=np.int64)]


def _mx_scale_exp(amax, maxf):
    """Smallest k with 2^k >= amax/maxf, k >= -127 (blockref rule)."""
    if amax == 0:
        return None
    need = amax / maxf
    k = int(np.ceil(np.log2(need))) if need > 0 else -127
    # exact correction in float64 (powers of two are exact)
    while 2.0 ** k < need:
        k += 1
    while k > -127 and 2.0 ** (k - 1) >= need:
        k -= 1
    return max(k, -127)


def mx_vec(x, elem_name, block=32):
    """Vectorized blockref.mx_quantize_block over rows of `block`.
    Returns (elem_codes (n,block) int64, deq (n,block) float64,
    scale_codes (n,) int64). For elem_name='INT8': symmetric int8
    elements, maxf=127, RNE via np.rint."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    assert x.shape[1] == block
    amax = np.max(np.abs(x), axis=1)
    codes = np.zeros_like(x, dtype=np.int64)
    deq = np.zeros_like(x)
    scodes = np.zeros(n, dtype=np.int64)
    if elem_name == 'INT8':
        maxf = 127.0
    else:
        maxf = float(FORMATS[elem_name].max_finite())
    for i in range(n):
        k = _mx_scale_exp(amax[i], maxf)
        if k is None:
            scodes[i] = 0
            continue
        scodes[i] = k + 127
        scale = 2.0 ** k
        if elem_name == 'INT8':
            q = np.rint(x[i] / scale).clip(-127, 127)
            codes[i] = q.astype(np.int64)
            deq[i] = q * scale
        else:
            c, d, _ = encode_vec(elem_name, x[i] / scale)
            codes[i] = c
            deq[i] = d * scale
    return codes, deq, scodes


def nvfp4_vec(x, global_scale, block=16):
    """Vectorized blockref.nvfp4_quantize_block. Returns (elem_codes,
    deq, block_scale_codes). global_scale: float."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    assert x.shape[1] == block
    G = float(global_scale)
    e4 = FORMATS['E4M3FN']
    mags = e4.positive_magnitudes()
    mag_vals = np.array([float(v) for v, _ in mags])
    mag_codes = np.array([c for _, c in mags], dtype=np.int64)
    min_pos = float(e4.min_positive())
    maxf = 6.0  # E2M1 max finite
    amax = np.max(np.abs(x), axis=1)
    codes = np.zeros_like(x, dtype=np.int64)
    deq = np.zeros_like(x)
    scodes = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if amax[i] == 0:
            scodes[i] = 0
            continue
        want = amax[i] / (G * maxf)
        j = np.searchsorted(mag_vals, want, side='right') - 1
        if j >= 0:
            sval = mag_vals[j]
            scodes[i] = mag_codes[j]
        else:
            sval = min_pos
            scodes[i] = mag_codes[0] if mag_vals[0] == min_pos else scodes[i]
            # min positive magnitude's code:
            scodes[i] = int(mags[1][1]) if mag_vals[0] == 0 else int(mag_codes[0])
        eff = G * sval
        c, d, _ = encode_vec('E2M1', x[i] / eff)
        codes[i] = c
        deq[i] = d * eff
    return codes, deq, scodes


def selfcheck(rng_seed=3, n_rand=4000, n_blocks=48):
    """Exact cross-checks of the fast paths against the Fraction
    references. Returns a report dict; raises on any mismatch."""
    rng = np.random.default_rng(rng_seed)
    rep = {}
    # scalar formats: code equality vs GenFloat.encode
    for name, fmt in FORMATS.items():
        xs = np.concatenate([
            rng.standard_normal(n_rand) * 0.05,
            rng.standard_normal(n_rand) * 2.0,
            rng.uniform(-1, 1, n_rand) * float(fmt.max_finite()) * 1.3,
            np.array([0.0, -0.0, float(fmt.max_finite()),
                      float(fmt.min_positive()) / 2,
                      float(fmt.min_positive()) * 0.75]),
        ])
        got_c, got_d, _ = encode_vec(name, xs)
        bad = 0
        for j, v in enumerate(xs):
            c_ref, _k = fmt.encode(Fraction(float(v)))
            if int(got_c[j]) != c_ref:
                bad += 1
        rep[f'encode_{name}'] = {'checked': len(xs), 'mismatches': bad}
        assert bad == 0, (name, bad)
        # decode roundtrip on all codes
        allc = np.arange(1 << fmt.nbits)
        dv = decode_vec(name, allc)
        for c in range(1 << fmt.nbits):
            k, v = fmt.decode(c)
            if k == 'finite':
                assert dv[c] == float(v), (name, c)
            else:
                assert np.isnan(dv[c]), (name, c)
    # MX blocks: dequant equality vs blockref (exact via Fraction)
    for elem in ('E4M3FN', 'E5M2', 'E3M2', 'E2M3', 'E2M1'):
        fmt = FORMATS[elem]
        xb = rng.standard_normal((n_blocks, 32)) * 0.05
        codes, deq, sc = mx_vec(xb, elem)
        bad = 0
        for i in range(n_blocks):
            rc, _rcc, rdq = blockref.mx_quantize_block(
                [Fraction(float(v)) for v in xb[i]], fmt)
            if int(sc[i]) != rc:
                bad += 1
                continue
            for j in range(32):
                if Fraction(float(deq[i][j])) != rdq[j]:
                    bad += 1
        rep[f'mx_{elem}'] = {'blocks': n_blocks, 'mismatches': bad}
        assert bad == 0, (elem, bad)
    # NVFP4 blocks
    xb = rng.standard_normal((n_blocks, 16)) * 0.05
    G = float(np.max(np.abs(xb))) / (448.0 * 6.0)
    codes, deq, sc = nvfp4_vec(xb, G)
    bad = 0
    max_rel = 0.0
    for i in range(n_blocks):
        rc, rcc, rdq = blockref.nvfp4_quantize_block(
            [Fraction(float(v)) for v in xb[i]], Fraction(G))
        if int(sc[i]) != rc:
            bad += 1
            continue
        for j in range(16):
            if int(codes[i][j]) != rcc[j]:
                bad += 1
            elif rdq[j] != 0:
                rel = abs(Fraction(float(deq[i][j])) - rdq[j]) / abs(rdq[j])
                max_rel = max(max_rel, float(rel))
    # NVFP4 equality standard: stored CODES exact (the quantization
    # decisions are the artifact); dequantized values agree to float64
    # rounding because the FP32 global scale makes eff a non-dyadic
    # product (exact in the Fraction reference, rounded in any finite
    # lane). MX above is held to exact dequant equality because its
    # power-of-two scales keep every product exact in float64.
    rep['nvfp4'] = {'blocks': n_blocks, 'code_mismatches': bad,
                    'deq_max_rel_diff': max_rel}
    assert bad == 0 and max_rel < 1e-12, ('nvfp4', bad, max_rel)
    return rep


if __name__ == '__main__':
    import json
    print(json.dumps(selfcheck(), indent=1))
