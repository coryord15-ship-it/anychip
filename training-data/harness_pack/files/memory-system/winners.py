"""winners.py - the AnyChip Dec 26 winners, as enforced code.

Companion to winners.json. Every rule here was measured in the batch
named in winners.json (correctness before speed; simulation-only
results were never promoted). This module is the staging quantizer
path the own-quantizer work (Step 1b, when Cory calls it) builds on:
it refuses the measured losers instead of merely documenting them.

Rules enforced:
  1. fp8 pick is fp8_e4m3 (pick_fp8).
  2. Bare fp4 is forbidden - fp4 quantization REQUIRES per-block
     scales (quantize_weights raises without a block size).
  3. Accumulation must be fp32 or better (check_accumulator /
     safe_dot raise on fp16 accumulation).
  4. int2 uses a percentile scale, never max|w|
     (quantize_int2_percentile).
  5. 3xBF16 split for fp32 fidelity (split3 / reconstruct3).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "vulkan_batchA"))
from fmtquant import FORMATS, max_finite, quantize_array_np  # noqa: E402

FP8_PICK = "fp8_e4m3"
ALLOWED_ACCUMULATORS = ("fp32", "fp64")


class RuleViolation(ValueError):
    pass


def pick_fp8():
    """The measured fp8 pick for this stack: fp8_e4m3.

    Real-tensor rel RMS (Qwen4 blk.10, batches A+B): e4m3 0.0294,
    e5m2 0.0527, e3m4 0.1660. The simulation winner e3m4 is the worst
    of the three on real weights."""
    return FORMATS[FP8_PICK]


def check_accumulator(dtype):
    """Rule: accumulation in fp32 or better, never fp16.

    Measured cost of an fp16 accumulator: dot rel RMS 0.013 (CPU,
    k=8192) and 0.034 (GPU, k=65536) vs 9.6e-07 / 3.7e-06 for fp32."""
    if str(dtype).lower() not in ALLOWED_ACCUMULATORS:
        raise RuleViolation(
            f"accumulator {dtype!r} violates the measured rule: "
            "accumulate in fp32 or better (fp16 accumulation measured "
            "~4 orders of magnitude worse on CPU and GPU)")
    return dtype


def safe_dot(a, b, accumulate="fp32"):
    """Dot product that refuses a sub-fp32 accumulator."""
    check_accumulator(accumulate)
    dt = np.float64 if accumulate == "fp64" else np.float32
    return dt(np.dot(np.asarray(a, dtype=dt), np.asarray(b, dtype=dt)))


def quantize_weights(values, fmt_name, block_size=None):
    """Quantize weights in a named packed format, winners enforced.

    fp4 formats REQUIRE block_size (per-block scales) - bare fp4
    measured 0.999 rel RMS on real weights, a total collapse.
    Returns (quantized_values_fp64, scales_or_None)."""
    v = np.asarray(values, dtype=np.float64)
    cand = FORMATS[fmt_name]
    if fmt_name.startswith("fp4"):
        if not block_size:
            raise RuleViolation(
                f"{fmt_name} without per-block scales is forbidden: "
                "bare fp4 measured rel RMS 0.999 on real Qwen4 weights "
                "(total collapse). Pass block_size (e.g. 32).")
        mf = max_finite(cand)
        out = np.empty_like(v)
        scales = np.empty(int(np.ceil(len(v) / block_size)))
        for i in range(0, len(v), block_size):
            blk = v[i:i + block_size]
            s = np.max(np.abs(blk)) / mf if np.max(np.abs(blk)) > 0 else 1.0
            scales[i // block_size] = s
            out[i:i + block_size] = quantize_array_np(blk / s, cand) * s
        return out, scales
    return quantize_array_np(v, cand), None


def quantize_int2_percentile(values, percentile=99.0):
    """int2 with a percentile scale - the batch 1 failure was the
    max-based scale, not the format. Measured (p99): synthetic
    w_rel_rms 0.401 vs max-scale 0.627; real weights 0.423 vs 0.965.
    Levels {-2,-1,0,1} x scale, same as batch 1."""
    v = np.asarray(values, dtype=np.float64)
    scale = np.percentile(np.abs(v), percentile) / 2.0
    if scale == 0:
        scale = 1.0
    q = np.clip(np.round(v / scale), -2, 1)
    return q * scale, scale


def _bf16_round(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def split3(w):
    """Split fp32 weights into 3 bf16 pieces (card 6: representation
    exact for fp32 inputs; three partial streams at 87% of fp32 GEMV
    speed on the 9070 XT). Accumulate the partial dots in fp32+."""
    w = np.asarray(w, dtype=np.float32)
    w0 = _bf16_round(w)
    w1 = _bf16_round(w - w0)
    w2 = _bf16_round(w - w0 - w1)
    return w0, w1, w2


def reconstruct3(parts):
    w0, w1, w2 = parts
    return (w0.astype(np.float64) + w1.astype(np.float64)
            + w2.astype(np.float64))
