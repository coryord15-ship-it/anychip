"""blockscale_fp4.py - per-block-scaled fp4 grading for the AnyChip
simulator extension (staging, Joe-side; the repo is untouched).

Why this exists: batches A+B measured bare fp4 (fp4_e2m1 and fp4_e1m2)
at rel RMS 0.999 on real Qwen4 weights - a total collapse, because a
sigma=0.027 tensor quantized against fp4's global step (smallest
nonzero 0.5) rounds to ~all zeros. winners.json therefore forbids bare
fp4 and allows fp4 only with per-block scales (the MXFP4 / NVFP4
shape). This module grades that legal form: each block of B weights
gets one scale, values are divided by the scale, quantized with the
SAME fmtquant quantizer the GPU harness was proven bit-exact against,
and multiplied back.

Scale modes:
  max_fp32 - s = max|block| / max_finite(format); the scale itself is
             kept at full precision (ideal-scale bound).
  max_e8m0 - s = smallest power of two >= max|block| / max_finite
             (MXFP-style e8m0 scale: 8-bit exponent-only, no mantissa).
             Costs a little accuracy vs the ideal scale; it is the
             scale real MX hardware actually carries.

Zero blocks get s = 1 (their quantized values are 0 under any scale).
"""
import math

import numpy as np

import fmtquant


def _e8m0_scale(raw):
    """Smallest power of two >= raw (raw > 0)."""
    if raw <= 0:
        return 1.0
    return float(2.0 ** math.ceil(math.log2(raw)))


def block_scale(block, cand, mode):
    amax = float(np.max(np.abs(block))) if block.size else 0.0
    if amax == 0.0:
        return 1.0
    raw = amax / fmtquant.max_finite(cand)
    if mode == "max_fp32":
        return raw
    if mode == "max_e8m0":
        return _e8m0_scale(raw)
    raise ValueError(f"unknown scale mode {mode!r}")


def quantize_blockscaled(values, cand, block_size, mode="max_fp32"):
    """Return (quantized_values, scales) for per-block-scaled fp4."""
    v = np.asarray(values, dtype=np.float64)
    out = np.empty_like(v)
    scales = []
    for i in range(0, len(v), block_size):
        blk = v[i:i + block_size]
        s = block_scale(blk, cand, mode)
        scales.append(s)
        out[i:i + block_size] = fmtquant.quantize_array_np(blk / s, cand) * s
    return out, np.array(scales)


def dot_rel_rms(orig, quant, draws=8, seed=20261226):
    """RMS dot error over seeded unit-gaussian activation draws,
    fp64 anchor - the batch 1 dot_rel_rms convention."""
    rng = np.random.default_rng(seed)
    o = np.asarray(orig, dtype=np.float64)
    q = np.asarray(quant, dtype=np.float64)
    errs, anchors = [], []
    for _ in range(draws):
        a = rng.standard_normal(len(o))
        d_o = float(np.dot(o, a))
        d_q = float(np.dot(q, a))
        errs.append(d_q - d_o)
        anchors.append(d_o)
    num = math.sqrt(float(np.mean(np.square(errs))))
    den = math.sqrt(float(np.mean(np.square(anchors))))
    return (num / den) if den else None


def grade(values, cand, block_size=None, mode="max_fp32"):
    """Elementwise metrics + dot grade. block_size=None means bare."""
    if block_size is None:
        q = fmtquant.quantize_array_np(np.asarray(values, dtype=np.float64), cand)
    else:
        q, _ = quantize_blockscaled(values, cand, block_size, mode)
    m = fmtquant.format_metrics(values, q)
    m["dot_rel_rms"] = dot_rel_rms(values, q)
    return m
