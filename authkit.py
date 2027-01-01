"""authkit — quantize/dequantize + scoring helpers for the AUTHENTICATION
campaign (end-to-end live tests of the house candidates).

Written fresh for this campaign from the spec definitions recorded in
house_types.json (element grids, block sizes, fp16 block scales). It does
NOT import format_simulator: a VM-side read of that file failed the
runtime's security checks on Dec 12, so this module re-implements the
campaign's quantize-to-grid + dequantize construction from the specs and
is validated against the capability campaign's published error
fingerprint before any verdict rests on it (see the authentication
stage report, Drop 0 - that report was never committed to this repo;
it lives in the project workspace, noted Jan 1, 2027).

Semantics (the campaign's construction):
- block specs: the flattened (row-major) value stream is cut into
  consecutive blocks of `block_size`; each block gets one fp16 scale,
  scale = fp16(amax / hi) rounded UP one fp16 ulp when the cast would
  shrink it, so rounded codes never exceed the grid; int elements round
  to nearest (ties to even) and clip to [-hi, hi]; float elements round
  to the element codebook (overflow clamps to the largest finite grid
  value, which the scale construction already guarantees).
- plain float specs: every value rounds directly to the format's
  codebook, no scale.
Codebooks are generated from (exp_bits, mantissa_bits, bias) with the
fn-style NaN convention (exponent all-ones + mantissa all-ones is NaN)
for the FP8-class grids, IEEE-style (exp all-ones = inf/nan, excluded)
for e1m2 and e4m11.
"""
import numpy as np

# ---------------------------------------------------------------- grids

def float_codebook(exp_bits, mant_bits, bias, fn_style=False):
    """Sorted array of the format's finite non-negative values."""
    vals = set()
    emax_field = (1 << exp_bits) - 1
    mmax = (1 << mant_bits) - 1
    for e in range(emax_field + 1):
        for m in range(mmax + 1):
            if e == emax_field:
                if fn_style:
                    if m == mmax:
                        continue  # the single NaN pattern
                else:
                    continue      # inf / nan territory
            if e == 0:
                v = (m / (1 << mant_bits)) * 2.0 ** (1 - bias)
            else:
                v = (1.0 + m / (1 << mant_bits)) * 2.0 ** (e - bias)
            vals.add(float(v))
    return np.array(sorted(vals), dtype=np.float64)


_CODEBOOKS = {
    # e1m2: bias = 2^(1-1)-1 = 0, so the subnormal step is 0.5 and the
    # grid for |x|<1 is {0, +/-0.5} — exactly the collapse the discovery
    # sweep recorded for F4-X1 (Drop 5). fn-style NaN exclusion.
    "e1m2": float_codebook(1, 2, 0, fn_style=True),
    "e4m11": float_codebook(4, 11, 7, fn_style=False),
    "e3m4": float_codebook(3, 4, 3, fn_style=True),
    "e4m3": float_codebook(4, 3, 7, fn_style=True),
}


def _round_to_codebook(x, cb):
    """Round |x| to the nearest codebook value; ties go to the even
    codebook index. x is a float64 ndarray of non-negative values."""
    idx = np.searchsorted(cb, x)
    idx = np.clip(idx, 1, len(cb) - 1)
    lo = cb[idx - 1]
    hi = cb[idx]
    d_lo = x - lo
    d_hi = hi - x
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx % 2) == 1))
    return np.where(pick_hi, hi, lo)


def _fp16_up(s):
    """The fp16 value of s, rounded up one ulp if the cast shrank it."""
    f = np.float16(s)
    if np.float64(f) < s:
        f = np.nextafter(f, np.float16(np.inf), dtype=np.float16)
    return np.float64(f)


# ---------------------------------------------------------------- specs
# name -> (kind, element, block_size) ; element is ("int", bits) or
# ("float", codebook-key)
SPECS = {
    "blk_int8el_b16_fp16": ("block", ("int", 8), 16),
    "B8-X2": ("block", ("int", 8), 32),          # blk_int8el_b32_fp16
    "B8-X1": ("block", ("float", "e3m4"), 32),   # blk_f8_e3m4_b32_fp16
    "blk_f8_e4m3_b32_fp16": ("block", ("float", "e4m3"), 32),
    "blk_int4el_b16_fp16": ("block", ("int", 4), 16),
    "B4-X1": ("block", ("int", 4), 32),          # blk_int4el_b32_fp16
    "F4-X1": ("float", ("float", "e1m2"), None),  # f4_e1m2
    "f16_e4m11": ("float", ("float", "e4m11"), None),
}

CANDIDATE_ORDER = [  # published GEMM-error order (capability campaign)
    "f16_e4m11", "blk_int8el_b16_fp16", "B8-X2", "B8-X1",
    "blk_f8_e4m3_b32_fp16", "blk_int4el_b16_fp16", "B4-X1", "F4-X1",
]

PUBLISHED_GEMM_ERR = {  # rel-RMS vs FP64 anchor, Qwen4 operands (job05/07/09e)
    "f16_e4m11": 2.41e-04,
    "blk_int8el_b16_fp16": 6.39e-03,
    "B8-X2": 7.46e-03,
    "B8-X1": 1.50e-02,
    "blk_f8_e4m3_b32_fp16": 3.03e-02,
    "blk_int4el_b16_fp16": 1.16e-01,
    "B4-X1": 1.35e-01,
    "F4-X1": 1.0,
}


def quantize_values(x, spec_name):
    """Return the quantize->dequantize image of flat float64 array x
    under the named candidate spec (the campaign's construction)."""
    kind, elem, bs = SPECS[spec_name]
    x = np.asarray(x, dtype=np.float64).ravel()
    if kind == "float":
        cb = _CODEBOOKS[elem[1]]
        return np.sign(x) * _round_to_codebook(np.abs(x), cb)
    # block kinds
    pad = (-len(x)) % bs
    xp = np.concatenate([x, np.zeros(pad)]) if pad else x
    blocks = xp.reshape(-1, bs)
    amax = np.max(np.abs(blocks), axis=1)
    out = np.zeros_like(blocks)
    nz = amax > 0.0
    if elem[0] == "int":
        hi = float(2 ** (elem[1] - 1) - 1)
        scales = np.array([_fp16_up(a / hi) if a > 0 else 1.0 for a in amax])
        codes = np.rint(blocks / scales[:, None])
        codes = np.clip(codes, -hi, hi)
        out = codes * scales[:, None]
    else:
        cb = _CODEBOOKS[elem[1]]
        top = cb[-1]
        scales = np.array([_fp16_up(a / top) if a > 0 else 1.0 for a in amax])
        normed = blocks / scales[:, None]
        out = np.sign(normed) * _round_to_codebook(np.abs(normed), cb)
        out = out * scales[:, None]
    out[~nz] = 0.0
    return out.ravel()[:len(x)]


def quantize_matrix(w, spec_name):
    """quantize_values over a 2D matrix (flattened row-major)."""
    w = np.asarray(w, dtype=np.float64)
    return quantize_values(w.ravel(), spec_name).reshape(w.shape)


def rel_rms(orig, sim):
    o = np.asarray(orig, dtype=np.float64)
    s = np.asarray(sim, dtype=np.float64)
    num = float(np.sum((s - o) ** 2))
    den = float(np.sum(o ** 2))
    return (num / den) ** 0.5 if den > 0 else 0.0
