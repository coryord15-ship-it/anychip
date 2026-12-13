#!/usr/bin/env python3
"""type_profiler.py - component 1 of the type-design kit (Dec 12, 2026).

Profiles a real tensor distribution so the format simulator (component 2)
and the sweep (component 3) work from measured data, not guesses.

What it reports, per finite value set:
  - count / zeros / non-finite (inf, nan) counts - non-finite values are
    counted and EXCLUDED from the finite statistics, never silently folded in
  - min / max / mean / stdev (population) / abs_max
  - nearest-rank percentiles of |x|: p50, p90, p99, p99.9
  - binary exponent histogram from math.frexp (x = m * 2**e, 0.5 <= |m| < 1):
    exponent_min / exponent_max over non-zero finite values
  - range pressure against published anchors (house labels, not new facts):
    frac_abs_gt_fp16_max  - fraction of finite |x| > 65504 (fp16 max finite)
    frac_abs_lt_fp16_min_normal - fraction of non-zero finite |x| < 2**-14
    (fp16 smallest normal); both are plain comparisons against those anchors

Stdlib only. Deterministic: same input -> same output dict.

Extensions (same component, added to the brief's spec; the core above is
unchanged):
  - load_tensor(path): .npy (any numeric dtype) and raw float32 .bin
    loaders returning a numpy float64 array. numpy is imported lazily
    inside the loader, so the profiling core stays stdlib-only; unknown
    extensions raise - the loader never guesses a file format.
  - signed percentiles p01/p1/p50/p99/p999 (nearest-rank, same convention
    as the abs percentiles), zero_fraction, pow2_bucket_fractions
    (fraction of finite values with |x| in [2**k, 2**(k+1))), and the
    outlier structure: range_tax_bits = log2(abs_max / abs_p999) - how
    many bits of range the top 0.1% of values force every other value
    to pay for.
  - wasted_bits_notes(profile): plain-language notes that make the
    wasted bits visible, each citing the measured numbers.
  - histogram_text(profile): the binade histogram as compact text bars.
"""
import json
import math
import os
import sys

FP16_MAX_FINITE = 65504.0          # published: IEEE 754 binary16 max finite
FP16_MIN_NORMAL = 2.0 ** -14       # published: IEEE 754 binary16 min normal


def _percentile(sorted_vals, pct):
    """Nearest-rank percentile; pct in (0, 100]. Empty -> None."""
    if not sorted_vals:
        return None
    rank = max(1, math.ceil(pct / 100.0 * len(sorted_vals)))
    return sorted_vals[min(rank, len(sorted_vals)) - 1]


def profile(values):
    """Profile an iterable of numbers. Returns a plain dict (JSON-safe)."""
    vals = [float(v) for v in values]
    finite = [v for v in vals if math.isfinite(v)]
    nonzero = [v for v in finite if v != 0.0]
    abs_sorted = sorted(abs(v) for v in finite)
    out = {
        "count": len(vals),
        "finite_count": len(finite),
        "zero_count": sum(1 for v in finite if v == 0.0),
        "inf_count": sum(1 for v in vals if math.isinf(v)),
        "nan_count": sum(1 for v in vals if math.isnan(v)),
        "min": None, "max": None, "mean": None, "stdev": None,
        "abs_max": None,
        "abs_p50": None, "abs_p90": None, "abs_p99": None, "abs_p999": None,
        "exponent_min": None, "exponent_max": None,
        "exponent_histogram": {},
        "frac_abs_gt_fp16_max": None,
        "frac_abs_lt_fp16_min_normal": None,
        "zero_fraction": None,
        "p01": None, "p1": None, "p50": None, "p99": None, "p999": None,
        "pow2_bucket_fractions": {},
        "range_tax_bits": None,
        "binades_spanned": None,
    }
    if not finite:
        return out
    mean = math.fsum(finite) / len(finite)
    var = math.fsum((v - mean) ** 2 for v in finite) / len(finite)
    signed_sorted = sorted(finite)
    out.update({
        "min": min(finite), "max": max(finite),
        "mean": mean, "stdev": math.sqrt(var),
        "abs_max": abs_sorted[-1],
        "abs_p50": _percentile(abs_sorted, 50),
        "abs_p90": _percentile(abs_sorted, 90),
        "abs_p99": _percentile(abs_sorted, 99),
        "abs_p999": _percentile(abs_sorted, 99.9),
        "frac_abs_gt_fp16_max":
            sum(1 for v in finite if abs(v) > FP16_MAX_FINITE) / len(finite),
        "zero_fraction": out["zero_count"] / len(finite),
        "p01": _percentile(signed_sorted, 0.1),
        "p1": _percentile(signed_sorted, 1),
        "p50": _percentile(signed_sorted, 50),
        "p99": _percentile(signed_sorted, 99),
        "p999": _percentile(signed_sorted, 99.9),
    })
    if out["abs_p999"] and out["abs_max"]:
        out["range_tax_bits"] = math.log2(out["abs_max"] / out["abs_p999"])
    if nonzero:
        exps = [math.frexp(v)[1] for v in nonzero]
        hist = {}
        for e in exps:
            hist[e] = hist.get(e, 0) + 1
        out.update({
            "exponent_min": min(exps), "exponent_max": max(exps),
            "exponent_histogram": {str(e): hist[e] for e in sorted(hist)},
            "frac_abs_lt_fp16_min_normal":
                sum(1 for v in nonzero if abs(v) < FP16_MIN_NORMAL) / len(nonzero),
            # frexp exponent e means |x| in [2**(e-1), 2**e): bucket k = e-1
            "pow2_bucket_fractions":
                {str(e - 1): hist[e] / len(finite) for e in sorted(hist)},
            "binades_spanned": max(exps) - min(exps) + 1,
        })
    return out


def load_tensor(path):
    """Load a tensor file as a flat numpy float64 array.

    .npy: any numeric dtype (float32/float64/int arrays included).
    .bin: raw little-endian float32, nothing else - no header guessing.
    Any other extension raises ValueError. numpy is imported here, lazily,
    so the profiling core above stays stdlib-only.
    """
    ext = os.path.splitext(str(path))[1].lower()
    if ext not in (".npy", ".bin"):
        raise ValueError(
            f"load_tensor: unsupported extension {ext!r} for {path!r} "
            "(expected .npy or .bin) - refusing to guess the format")
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "load_tensor needs numpy, which is not importable here") from exc
    if ext == ".npy":
        arr = np.load(path)
        if arr.dtype.kind not in "fiu":
            raise ValueError(
                f"load_tensor: {path!r} has non-numeric dtype {arr.dtype}")
        return arr.astype(np.float64).ravel()
    return np.fromfile(path, dtype="<f4").astype(np.float64)


def wasted_bits_notes(prof):
    """Plain-language notes making the wasted bits visible. Each note
    cites the measured numbers it rests on; no numbers, no note."""
    notes = []
    if not prof.get("finite_count"):
        return ["No finite values to profile - nothing to design against."]
    tax = prof.get("range_tax_bits")
    p999 = prof.get("abs_p999")
    abs_max = prof.get("abs_max")
    if tax is not None and tax >= 1.0 and p999 is not None:
        notes.append(
            f"Range tax: the top 0.1% of values stretch the range by "
            f"{tax:.1f} bits. 99.9% of values fit in [-{p999:.6g}, {p999:.6g}] "
            f"but the format must span out to {abs_max:.6g} - every value "
            f"pays exponent range that only the outliers use. Block scaling "
            f"or outlier handling is what buys that range back.")
    span = prof.get("binades_spanned")
    if span is not None:
        lo = 2.0 ** (prof["exponent_min"] - 1)
        hi = 2.0 ** prof["exponent_max"]
        notes.append(
            f"Values span {span} powers of two (from {lo:.6g} up to "
            f"{hi:.6g}). A format whose exponent covers far more binades "
            f"than that is spending bits on range this tensor never uses.")
    zf = prof.get("zero_fraction")
    if zf is not None and zf >= 0.5:
        notes.append(
            f"{zf:.1%} of values are exact zeros - for this tensor, "
            f"sparsity dominates precision; a dense format spends its bits "
            f"describing zeros.")
    gt = prof.get("frac_abs_gt_fp16_max")
    if gt:
        notes.append(
            f"{gt:.2%} of values exceed 65504, fp16's largest finite "
            f"value - in fp16 they overflow to infinity.")
    lt = prof.get("frac_abs_lt_fp16_min_normal")
    if lt is not None and lt >= 0.01:
        notes.append(
            f"{lt:.1%} of non-zero values sit below 2^-14, fp16's "
            f"smallest normal - in fp16 they survive only as subnormals, "
            f"losing mantissa bits the smaller they get.")
    if abs_max is not None and abs_max > 448.0:
        notes.append(
            f"Values reach {abs_max:.6g}, past FP8 E4M3's max of 448 - "
            f"unscaled FP8 E4M3 would saturate them; it needs a scale "
            f"factor (per-tensor or per-block) to cover this tensor.")
    if not notes:
        notes.append(
            "No obvious waste: the range is honest, zeros are rare, and "
            "nothing overflows the common formats' anchors.")
    return notes


def histogram_text(prof, width=40):
    """The binade histogram as compact text bars, one line per bucket
    [2**k, 2**(k+1)). Empty string when there is nothing to draw."""
    hist = prof.get("exponent_histogram") or {}
    if not hist:
        return ""
    counts = {int(e) - 1: c for e, c in hist.items()}
    peak = max(counts.values())
    lines = []
    for k in sorted(counts):
        bar = "#" * max(1, round(width * counts[k] / peak))
        lines.append(f"2^{k:<4d} .. 2^{k + 1:<4d} | {bar} {counts[k]}")
    return "\n".join(lines)


def profile_json(obj):
    """Profile a loaded JSON value: a flat list, or {\"values\": [...]}."""
    if isinstance(obj, dict):
        obj = obj.get("values")
    if not isinstance(obj, list):
        raise ValueError("expected a JSON list of numbers or {\"values\": [...]}")
    return profile(obj)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    if len(args) != 1 or flags - {"--notes", "--histogram"}:
        print("usage: type_profiler.py <file.json|.npy|.bin> "
              "[--notes] [--histogram]", file=sys.stderr)
        raise SystemExit(2)
    path = args[0]
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as fh:
            prof = profile_json(json.load(fh))
    else:
        prof = profile(load_tensor(path))
    print(json.dumps(prof, indent=2, sort_keys=True))
    if "--histogram" in flags:
        text = histogram_text(prof)
        if text:
            print(text)
    if "--notes" in flags:
        for note in wasted_bits_notes(prof):
            print(f"note: {note}")
