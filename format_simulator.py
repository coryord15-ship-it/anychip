#!/usr/bin/env python3
"""format_simulator.py - component 2 of the type-design kit (Dec 12, 2026).

Simulates a candidate binary floating-point layout on real values (from
type_profiler.py's distributions) and reports the error against the
original values as the anchor. This is CPU-side simulation only: it makes
no claim that any device implements the candidate.

Candidate layout (a plain dict):
  name        - required, non-empty string
  exponent    - exponent bits, int >= 1
  mantissa    - stored mantissa (fraction) bits, int >= 0
  sign        - 1 (default) or 0; unsigned candidates reject negatives
  bias        - optional int; default published IEEE-style 2**(e-1)-1
  subnormals  - optional bool (default True); False flushes below-min-normal
                magnitudes to zero (values that round up to min-normal stay)
  overflow    - optional "inf" (default) or "clamp" (saturate to max finite)
  top_field   - optional "reserved" (default: the all-ones exponent field
                is inf/NaN space, IEEE-style), "fn" (OCP FP8 FN-style: the
                top field is numeric except the all-ones mantissa, which
                is NaN - this is what makes FP8 E4M3's max 448, not 240),
                or "full" (every field is numeric: FNUZ FP8, FP4, FP6)

Quantization is round-to-nearest, ties-to-even, matching IEEE 754.
Non-finite inputs are preserved (inf -> inf, nan -> nan) and excluded from
error statistics, never folded in. Overflow in "inf" mode produces inf and
is counted, and likewise excluded from error statistics (its error is not
finite); in "clamp" mode the clamped value's error IS finite and counted.
Underflow to zero and subnormal results are counted.

A candidate can also be built from a published dtype_registry float entry
(candidate_from_registry). House candidates live in a SEPARATE experimental
file (load_candidates); the published registry is never written by this tool.

Stdlib only. Deterministic: same input -> same output dict.

Extensions (same component; the scalar float core above is unchanged):
  - simulate() also reports rel_rms_error, snr_db and exact_fraction.
  - candidate_from_registry applies the published semantics the registry
    documents in prose (OFP8 E4M3 saturates at 448 with no infinity;
    FNUZ biases 8/16; FP4/FP6 have no inf/NaN) - see _REGISTRY_SEMANTICS.
  - Spec dicts beyond plain floats, for the sweep: kind "int" is
    symmetric per-tensor integer quantization (one fp32 scale per
    tensor), and kind "block" is a block-scaled format - an element
    (float layout or int) plus one shared scale per block, the MX/NVFP4
    shape. simulate_spec() scores any spec with the same metrics dict
    as simulate(), plus bits_per_value: the TRUE cost per value,
    including the amortized scale. The vectorized numpy quantizer used
    for block elements is verified against quantize_one in the tests.
"""
import json
import math
import sys

import dtype_registry


def _round_ties_even(scaled):
    """Round a non-negative float to the nearest int, ties to even."""
    floor = math.floor(scaled)
    frac = scaled - floor
    if frac > 0.5 or (frac == 0.5 and floor % 2 == 1):
        floor += 1
    return int(floor)


def validate_candidate(cand):
    """Return a list of errors (empty = valid). Never guesses defaults
    for required fields."""
    errors = []
    if not isinstance(cand, dict):
        return ["candidate must be a dict"]
    if not cand.get("name"):
        errors.append("candidate missing name")
    exp, mant = cand.get("exponent"), cand.get("mantissa")
    if not isinstance(exp, int) or isinstance(exp, bool) or exp < 1:
        errors.append("exponent must be an int >= 1")
    if not isinstance(mant, int) or isinstance(mant, bool) or mant < 0:
        errors.append("mantissa must be an int >= 0")
    sign = cand.get("sign", 1)
    if sign not in (0, 1):
        errors.append("sign must be 0 or 1")
    if "bias" in cand and (not isinstance(cand["bias"], int) or isinstance(cand["bias"], bool)):
        errors.append("bias must be an int")
    if "subnormals" in cand and not isinstance(cand["subnormals"], bool):
        errors.append("subnormals must be a bool")
    if cand.get("overflow", "inf") not in ("inf", "clamp"):
        errors.append('overflow must be "inf" or "clamp"')
    if cand.get("top_field", "reserved") not in ("reserved", "fn", "full"):
        errors.append('top_field must be "reserved", "fn" or "full"')
    if cand.get("top_field") == "fn" and isinstance(mant, int) and mant < 1:
        errors.append('top_field "fn" needs mantissa >= 1 (its NaN is a mantissa pattern)')
    if not errors:
        total = sign + exp + mant
        if total > 64:
            errors.append(f"total bits {total} > 64")
    return errors


def _params(cand):
    errors = validate_candidate(cand)
    if errors:
        raise ValueError("invalid candidate: " + "; ".join(errors))
    exp = cand["exponent"]
    return {
        "name": cand["name"],
        "exponent": exp,
        "mantissa": cand["mantissa"],
        "sign": cand.get("sign", 1),
        "bias": cand.get("bias", 2 ** (exp - 1) - 1),
        "subnormals": cand.get("subnormals", True),
        "overflow": cand.get("overflow", "inf"),
        "top_field": cand.get("top_field", "reserved"),
    }


def _max_unbiased(p):
    """Largest unbiased exponent of a finite value. The reserved top
    field stops one short; fn/full formats use every field."""
    top = 2 ** p["exponent"] - (2 if p["top_field"] == "reserved" else 1)
    return top - p["bias"]


def bits_per_element(cand):
    p = _params(cand)
    return p["sign"] + p["exponent"] + p["mantissa"]


def max_finite(cand):
    p = _params(cand)
    max_unbiased = _max_unbiased(p)
    if p["top_field"] == "fn":
        # Top field is numeric except the all-ones mantissa (the NaN),
        # so the largest mantissa there is one step below full.
        return (1.0 + (2 ** p["mantissa"] - 2) / 2.0 ** p["mantissa"]) \
            * 2.0 ** max_unbiased
    return (2.0 - 2.0 ** (-p["mantissa"])) * 2.0 ** max_unbiased


def min_normal(cand):
    p = _params(cand)
    return 2.0 ** (1 - p["bias"])


def quantize_one(value, cand):
    """Quantize one number into the candidate layout; returns a float."""
    p = _params(cand)
    x = float(value)
    if math.isnan(x):
        return float("nan")
    if p["sign"] == 0 and x < 0:
        raise ValueError(f"unsigned candidate {p['name']} cannot hold {x}")
    if math.isinf(x):
        return x
    if x == 0.0:
        return 0.0
    sign = -1.0 if x < 0 else 1.0
    ax = abs(x)
    bias, mant = p["bias"], p["mantissa"]
    max_unbiased = _max_unbiased(p)
    min_norm_unbiased = 1 - bias
    mf, me = math.frexp(ax)  # ax = mf * 2**me, 0.5 <= mf < 1
    unbiased = me - 1

    def overflow_result():
        if p["overflow"] == "clamp":
            return sign * max_finite(cand)
        return sign * float("inf")

    if unbiased > max_unbiased:
        return overflow_result()
    if unbiased >= min_norm_unbiased:
        frac = mf * 2.0 - 1.0  # in [0, 1)
        q = _round_ties_even(frac * 2.0 ** mant)
        if q >= 2 ** mant:  # rounding carried into the next binade
            q = 0
            unbiased += 1
            if unbiased > max_unbiased:
                return overflow_result()
        if p["top_field"] == "fn" and unbiased == max_unbiased \
                and q >= 2 ** mant - 1:
            # That mantissa pattern is the NaN in an FN format; the
            # largest finite value is the honest result (saturate).
            return sign * max_finite(cand)
        return sign * (1.0 + q / 2.0 ** mant) * 2.0 ** unbiased
    # Below min normal.
    if not p["subnormals"]:
        # Flush unless the value rounds up to at least min normal.
        if ax < 2.0 ** min_norm_unbiased - 2.0 ** (min_norm_unbiased - mant - 1):
            return 0.0
        return sign * 2.0 ** min_norm_unbiased
    step = 2.0 ** (min_norm_unbiased - mant)
    q = _round_ties_even(ax / step)
    if q == 0:
        return 0.0
    return sign * q * step


def simulate(values, cand):
    """Simulate the candidate over values; error is vs the originals (anchor).

    Returns a JSON-safe dict. Error stats cover finite inputs whose
    simulated value is also finite; overflow-to-inf and non-finite inputs
    are counted separately.
    """
    p = _params(cand)
    vals = [float(v) for v in values]
    out_vals = [quantize_one(v, cand) for v in vals]
    errors = []
    rel_errors = []
    covered_sq = []
    exact = overflowed = underflowed = subnormal_count = 0
    min_norm = 2.0 ** (1 - p["bias"])
    for orig, sim in zip(vals, out_vals):
        if not math.isfinite(orig):
            continue
        if math.isinf(sim):
            overflowed += 1
            continue
        err = abs(sim - orig)
        errors.append(err)
        covered_sq.append(orig * orig)
        if orig != 0.0:
            rel_errors.append(err / abs(orig))
        if err == 0.0:
            exact += 1
        if sim == 0.0 and orig != 0.0:
            underflowed += 1
        elif 0.0 < abs(sim) < min_norm:
            subnormal_count += 1
    n = len(errors)
    rms = (math.sqrt(math.fsum(e * e for e in errors) / n) if n else None)
    anchor_rms = (math.sqrt(math.fsum(covered_sq) / n) if n else None)
    return {
        "candidate": p["name"],
        "bits_per_element": p["sign"] + p["exponent"] + p["mantissa"],
        "count": len(vals),
        "finite_count": sum(1 for v in vals if math.isfinite(v)),
        "exact_count": exact,
        "overflow_count": overflowed,
        "underflow_to_zero_count": underflowed,
        "subnormal_count": subnormal_count,
        "max_abs_error": max(errors) if errors else None,
        "mean_abs_error": (math.fsum(errors) / n) if n else None,
        "rms_error": rms,
        "max_rel_error": max(rel_errors) if rel_errors else None,
        # Kit-wide metrics: relative RMS (RMS error over the RMS of the
        # covered originals), SNR in dB, and the exact-value fraction.
        "rel_rms_error": (rms / anchor_rms) if rms is not None and anchor_rms else None,
        "snr_db": (20.0 * math.log10(anchor_rms / rms)
                   if rms and anchor_rms else (float("inf") if rms == 0.0 and anchor_rms else None)),
        "exact_fraction": (exact / n) if n else None,
        "values": [v if math.isfinite(v) else str(v) for v in out_vals],
    }


# Published semantics the registry documents in each entry's own text
# (created_for / notes) but its anatomy block does not carry as numbers:
# OFP8 E4M3 "drops infinity entirely (NaN only)"; the FNUZ family has "no
# infinity or signed zero" and a bias one higher than OCP (8 for E4M3,
# 16 for E5M2, per the registry notes); FP4/FP6 are MX element encodings
# with no infinities or NaNs at all. Without these, a registry-built
# E4M3 would wrongly overflow to inf past 240 instead of saturating at
# its published max of 448.
_REGISTRY_SEMANTICS = {
    "fp8_e4m3": {"overflow": "clamp", "top_field": "fn"},
    "fp8_e4m3_fnuz": {"overflow": "clamp", "top_field": "full", "bias": 8},
    "fp8_e5m2_fnuz": {"overflow": "clamp", "top_field": "full", "bias": 16},
    "fp4_e2m1": {"overflow": "clamp", "top_field": "full"},
    "fp6_e3m2": {"overflow": "clamp", "top_field": "full"},
    "fp6_e2m3": {"overflow": "clamp", "top_field": "full"},
}


def candidate_from_registry(name, data=None):
    """Build a candidate from a published registry float entry."""
    entry = dtype_registry.lookup(name, data)
    if entry is None:
        raise ValueError(f"no registry type named {name}")
    anat = entry.get("anatomy", {})
    if entry.get("kind") != "float" or anat.get("encoding") == "decimal" \
            or "exponent" not in anat or "mantissa" not in anat:
        raise ValueError(f"registry type {entry['name']} is not a binary float layout")
    cand = {"name": entry["name"], "exponent": anat["exponent"],
            "mantissa": anat["mantissa"], "sign": anat.get("sign", 1)}
    cand.update(_REGISTRY_SEMANTICS.get(entry["name"], {}))
    return cand


def load_candidates(path):
    """Load house candidates from a SEPARATE experimental JSON file:
    a list of candidate dicts, or {"candidates": [...]}. The published
    registry is not read as candidates and is never written here."""
    with open(path, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    if isinstance(obj, dict):
        obj = obj.get("candidates")
    if not isinstance(obj, list) or not obj:
        raise ValueError("expected a non-empty JSON list of candidates or {\"candidates\": [...]}")
    for cand in obj:
        errors = validate_candidate(cand)
        if errors:
            raise ValueError(f"candidate {cand.get('name')!r} invalid: " + "; ".join(errors))
    names = [c["name"] for c in obj]
    if len(set(names)) != len(names):
        raise ValueError("duplicate candidate names")
    return obj


# ---------------------------------------------------------------------
# Spec machinery: int quantization and block-scaled formats.
# A spec is a candidate dict with an optional "kind":
#   "float" (default) - a plain layout dict as above
#   "int"   - {"kind": "int", "name": ..., "bits": B, "signed": bool}
#             symmetric per-tensor quantization: one fp32 scale maps the
#             tensor's largest magnitude onto the largest code.
#   "block" - {"kind": "block", "name": ..., "element": <float layout
#             dict or int spec>, "block_size": N, "scale": KIND} where
#             KIND is "e8m0" | "fp8_e4m3" | "fp16" | "fp32": the stored
#             scale is the smallest representable value of that kind
#             that is >= the ideal scale, so elements never overflow
#             from scale rounding (they can still saturate if the ideal
#             scale itself exceeds the scale kind's range).
# ---------------------------------------------------------------------

SCALE_BITS = {"e8m0": 8, "fp8_e4m3": 8, "fp16": 16, "fp32": 32}


def _np():
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "int/block spec simulation needs numpy, which is not "
            "importable here") from exc
    return np


def validate_spec(spec):
    """Validate any spec kind. Returns a list of errors (empty = valid)."""
    if not isinstance(spec, dict):
        return ["spec must be a dict"]
    kind = spec.get("kind", "float")
    if kind == "float":
        return validate_candidate(spec)
    if not spec.get("name"):
        return ["spec missing name"]
    if kind == "int":
        errors = []
        bits = spec.get("bits")
        if not isinstance(bits, int) or isinstance(bits, bool) or not 1 <= bits <= 64:
            errors.append("int spec bits must be an int in 1..64")
        if "signed" in spec and not isinstance(spec["signed"], bool):
            errors.append("int spec signed must be a bool")
        return errors
    if kind == "block":
        errors = []
        elem = spec.get("element")
        if not isinstance(elem, dict):
            errors.append("block spec needs an element spec dict")
        elif elem.get("kind", "float") == "float":
            el = dict(elem)
            el.setdefault("name", spec["name"] + "-element")
            errors += [f"element: {e}" for e in validate_candidate(el)]
        elif elem.get("kind") == "int":
            errors += [f"element: {e}" for e in validate_spec(elem)]
        else:
            errors.append("block element kind must be float or int")
        bs = spec.get("block_size")
        if not isinstance(bs, int) or isinstance(bs, bool) or bs < 2:
            errors.append("block_size must be an int >= 2")
        if spec.get("scale") not in SCALE_BITS:
            errors.append(f"scale must be one of {sorted(SCALE_BITS)}")
        return errors
    return [f"unknown spec kind {kind!r}"]


def _spec_params(spec):
    errors = validate_spec(spec)
    if errors:
        raise ValueError("invalid spec: " + "; ".join(errors))
    return spec


def spec_bits_per_value(spec, n_values):
    """True bits per value, scale cost included. Floats: their width.
    Per-tensor int: width + one fp32 scale spread over the tensor.
    Block: element width + scale bits spread over the block."""
    _spec_params(spec)
    kind = spec.get("kind", "float")
    if kind == "float":
        return float(bits_per_element(spec))
    if kind == "int":
        return spec["bits"] + 32.0 / max(1, n_values)
    elem = spec["element"]
    elem_bits = elem["bits"] if elem.get("kind") == "int" \
        else float(bits_per_element(dict(elem, name=elem.get("name", "el"))))
    return elem_bits + SCALE_BITS[spec["scale"]] / spec["block_size"]


def _quantize_array(values, layout):
    """Vectorized twin of quantize_one for a float layout dict (normals,
    subnormals, all three top-field modes, inf/clamp overflow). The
    tests hold it to exact agreement with quantize_one. numpy-only."""
    np = _np()
    p = _params(dict(layout, name=layout.get("name", "vec")))
    x = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(x)
    out[np.isnan(x)] = np.nan
    finite = np.isfinite(x)
    if p["sign"] == 0 and np.any(x[finite] < 0):
        raise ValueError(f"unsigned candidate {p['name']} cannot hold negatives")
    out[np.isinf(x)] = x[np.isinf(x)]
    work = finite & (x != 0.0)
    if not np.any(work):
        return out
    sign = np.where(x < 0, -1.0, 1.0)
    ax = np.abs(x)
    bias, mant = p["bias"], p["mantissa"]
    max_unb = _max_unbiased(p)
    min_norm_unb = 1 - bias
    mf, me = np.frexp(np.where(work, ax, 1.0))
    unb = me - 1
    maxfin = max_finite(layout)
    res = np.zeros_like(x)

    def overflow_vals(mask):
        return sign[mask] * (maxfin if p["overflow"] == "clamp" else np.inf)

    over = work & (unb > max_unb)
    res[over] = overflow_vals(over)
    normal = work & ~over & (unb >= min_norm_unb)
    if np.any(normal):
        frac = mf[normal] * 2.0 - 1.0
        q = np.round(frac * 2.0 ** mant)  # np.round is ties-to-even
        u = unb[normal].astype(np.float64)
        carry = q >= 2.0 ** mant
        q = np.where(carry, 0.0, q)
        u = np.where(carry, u + 1.0, u)
        mag = (1.0 + q / 2.0 ** mant) * 2.0 ** u
        vals = sign[normal] * mag
        vals = np.where(u > max_unb, overflow_vals(normal), vals)
        if p["top_field"] == "fn":
            vals = np.where((u == max_unb) & (q >= 2 ** mant - 1),
                            sign[normal] * maxfin, vals)
        res[normal] = vals
    below = work & ~over & (unb < min_norm_unb)
    if np.any(below):
        if not p["subnormals"]:
            thresh = 2.0 ** min_norm_unb - 2.0 ** (min_norm_unb - mant - 1)
            res[below] = np.where(ax[below] < thresh, 0.0,
                                  sign[below] * 2.0 ** min_norm_unb)
        else:
            step = 2.0 ** (min_norm_unb - mant)
            q = np.round(ax[below] / step)
            res[below] = sign[below] * q * step
    out[work] = res[work]
    return out


def _e4m3_codebook():
    """All positive finite values of the OCP FP8 E4M3 layout, sorted."""
    layout = candidate_from_registry("fp8_e4m3")
    vals = set()
    for field in range(16):
        for mant in range(8):
            if field == 15 and mant == 7:
                continue  # the NaN pattern
            if field == 0:
                vals.add(mant * 2.0 ** (1 - 7 - 3))
            else:
                vals.add((1.0 + mant / 8.0) * 2.0 ** (field - 7))
    return sorted(vals)


def _scale_at_least(ideal, kind):
    """Smallest representable scale of the given kind that is >= ideal
    (ideal > 0). Saturates at the kind's largest scale."""
    np = _np()
    if kind == "e8m0":
        e = math.ceil(math.log2(ideal))
        return 2.0 ** max(-127, min(127, e))
    if kind == "fp8_e4m3":
        for v in _e4m3_codebook():
            if v >= ideal:
                return v
        return 448.0
    if kind == "fp16":
        s = float(np.float16(ideal))
        if s < ideal and math.isfinite(s):
            s = float(np.nextafter(np.float16(s), np.float16(np.inf)))
        return s
    if kind == "fp32":
        s = float(np.float32(ideal))
        if s < ideal and math.isfinite(s):
            s = float(np.nextafter(np.float32(s), np.float32(np.inf)))
        return s
    raise ValueError(f"unknown scale kind {kind!r}")


def _int_codes(x, bits, signed):
    """Symmetric quantization codes for one group with its own scale.
    Returns (decoded_values, scale). The scale is exact (fp64); for a
    per-tensor spec it is stored as one fp32 in the bits accounting."""
    np = _np()
    if signed:
        hi = 2 ** (bits - 1) - 1
        lo = -hi
    else:
        hi = 2 ** bits - 1
        lo = 0
    amax = float(np.max(np.abs(x))) if x.size else 0.0
    if signed:
        ideal = amax / hi if hi else 0.0
    else:
        ideal = float(np.max(x)) / hi if hi and x.size else 0.0
    if ideal == 0.0:
        return np.zeros_like(x), 1.0
    codes = np.clip(np.round(x / ideal), lo, hi)
    return codes * ideal, ideal


def quantize_spec(values, spec):
    """Simulate any spec over values; returns the simulated values as a
    list of floats. Non-finite inputs are refused for int/block specs
    (a shared scale over inf/nan is meaningless); the float path keeps
    simulate()'s preserve-and-count behaviour."""
    _spec_params(spec)
    kind = spec.get("kind", "float")
    vals = [float(v) for v in values]
    if kind == "float":
        return [quantize_one(v, spec) for v in vals]
    np = _np()
    x = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"spec {spec['name']}: int/block simulation "
                         "needs finite values")
    if kind == "int":
        decoded, _ = _int_codes(x, spec["bits"], spec.get("signed", True))
        return [float(v) for v in decoded]
    # block
    elem = spec["element"]
    bs = spec["block_size"]
    pad = (-len(x)) % bs
    xp = np.concatenate([x, np.zeros(pad)]) if pad else x
    blocks = xp.reshape(-1, bs)
    out = np.zeros_like(blocks)
    for i, block in enumerate(blocks):
        amax = float(np.max(np.abs(block)))
        if amax == 0.0:
            continue
        if elem.get("kind") == "int":
            hi = 2 ** (elem["bits"] - 1) - 1 if elem.get("signed", True) \
                else 2 ** elem["bits"] - 1
            scale = _scale_at_least(amax / hi, spec["scale"])
            lo = -hi if elem.get("signed", True) else 0
            codes = np.clip(np.round(block / scale), lo, hi)
            out[i] = codes * scale
        else:
            layout = dict(elem, name=elem.get("name", spec["name"] + "-element"),
                          overflow="clamp")
            scale = _scale_at_least(amax / max_finite(layout), spec["scale"])
            out[i] = _quantize_array(block / scale, layout) * scale
    return [float(v) for v in out.ravel()[:len(x)]]


def _metrics(name, vals, out_vals, elem_bits, bpv, overflowed):
    errors = []
    covered_sq = []
    rel_errors = []
    exact = underflowed = 0
    for orig, sim in zip(vals, out_vals):
        if not math.isfinite(orig) or not math.isfinite(sim):
            continue
        err = abs(sim - orig)
        errors.append(err)
        covered_sq.append(orig * orig)
        if orig != 0.0:
            rel_errors.append(err / abs(orig))
        if err == 0.0:
            exact += 1
        if sim == 0.0 and orig != 0.0:
            underflowed += 1
    n = len(errors)
    rms = (math.sqrt(math.fsum(e * e for e in errors) / n) if n else None)
    anchor_rms = (math.sqrt(math.fsum(covered_sq) / n) if n else None)
    return {
        "candidate": name,
        "bits_per_element": elem_bits,
        "bits_per_value": bpv,
        "count": len(vals),
        "finite_count": sum(1 for v in vals if math.isfinite(v)),
        "exact_count": exact,
        "overflow_count": overflowed,
        "underflow_to_zero_count": underflowed,
        "subnormal_count": 0,
        "max_abs_error": max(errors) if errors else None,
        "mean_abs_error": (math.fsum(errors) / n) if n else None,
        "rms_error": rms,
        "max_rel_error": max(rel_errors) if rel_errors else None,
        "rel_rms_error": (rms / anchor_rms) if rms is not None and anchor_rms else None,
        "snr_db": (20.0 * math.log10(anchor_rms / rms)
                   if rms and anchor_rms else (float("inf") if rms == 0.0 and anchor_rms else None)),
        "exact_fraction": (exact / n) if n else None,
        "values": [v if math.isfinite(v) else str(v) for v in out_vals],
    }


def simulate_spec(values, spec):
    """simulate() for any spec kind, with bits_per_value added. Float
    specs delegate to simulate() itself so there is one scalar truth."""
    _spec_params(spec)
    vals = [float(v) for v in values]
    kind = spec.get("kind", "float")
    if kind == "float":
        out = simulate(vals, spec)
        out["bits_per_value"] = float(out["bits_per_element"])
        return out
    out_vals = quantize_spec(vals, spec)
    elem_bits = spec["bits"] if kind == "int" else (
        spec["element"]["bits"] if spec["element"].get("kind") == "int"
        else bits_per_element(dict(spec["element"],
                                    name=spec["element"].get("name", "el"))))
    # Overflow for int/block: a finite input whose magnitude the format
    # had to pull in (saturation), counted honestly rather than hidden.
    overflowed = 0
    if kind == "block" and spec["element"].get("kind") != "int":
        layout = dict(spec["element"], overflow="clamp")
        elem_max = max_finite(layout)
        np = _np()
        x = np.asarray(vals)
        bs = spec["block_size"]
        pad = (-len(x)) % bs
        xp = np.concatenate([x, np.zeros(pad)]) if pad else x
        for block in xp.reshape(-1, bs):
            amax = float(np.max(np.abs(block)))
            if amax == 0.0:
                continue
            scale = _scale_at_least(amax / elem_max, spec["scale"])
            overflowed += int(np.sum(np.abs(block) > elem_max * scale))
    return _metrics(spec["name"], vals, out_vals, elem_bits,
                    spec_bits_per_value(spec, len(vals)), overflowed)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: format_simulator.py <values.json> <candidate-name-or-file.json>",
              file=sys.stderr)
        raise SystemExit(2)
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    values = obj.get("values") if isinstance(obj, dict) else obj
    try:
        cand = candidate_from_registry(sys.argv[2])
        cands = [cand]
    except (ValueError, FileNotFoundError):
        cands = load_candidates(sys.argv[2])
    for c in cands:
        print(json.dumps(simulate(values, c), indent=2, sort_keys=True))
