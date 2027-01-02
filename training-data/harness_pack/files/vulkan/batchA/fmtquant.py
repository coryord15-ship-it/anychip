"""fmtquant.py - host-side format machinery for AnyChip Vulkan batch A.

The quantizer below is a verbatim-semantics copy of the repo's
format_simulator.quantize_one (same rounding, same top-field/overflow
rules), so the GPU probe grades exactly the formats the simulator graded.
On top of it: a bit-pattern codebook per format (pattern -> decoded value)
and an encoder (value -> pattern) proven locally to satisfy
decode(encode(quantize_one(x))) == quantize_one(x) on the full sim set.

fp4_e1m2 wart, documented: with bias 0 and a reserved top field, the
scalar quantizer's subnormal path can round up to 2.0 (the q=4 carry),
a value whose bit pattern (E=1,M=0) the reserved semantics would call
+inf. The packed decoder therefore treats e1m2's top field numerically
(E=1 decodes as (1+M/4)*2^1), which reproduces every value the scalar
quantizer emits; values the scalar quantizer sends to inf (overflow)
are counted and excluded from dot vectors, exactly as the simulator
excludes them from its error statistics.
"""
import math

# Candidate dicts, built exactly as format_simulator.candidate_from_registry
# builds them (registry anatomy + _REGISTRY_SEMANTICS overrides).
FORMATS = {
    "fp4_e2m1": {"name": "fp4_e2m1", "exponent": 2, "mantissa": 1, "sign": 1,
                 "overflow": "clamp", "top_field": "full"},
    "fp4_e1m2": {"name": "fp4_e1m2", "exponent": 1, "mantissa": 2, "sign": 1},
    "fp8_e4m3": {"name": "fp8_e4m3", "exponent": 4, "mantissa": 3, "sign": 1,
                 "overflow": "clamp", "top_field": "fn"},
    "fp8_e5m2": {"name": "fp8_e5m2", "exponent": 5, "mantissa": 2, "sign": 1},
    "fp8_e3m4": {"name": "fp8_e3m4", "exponent": 3, "mantissa": 4, "sign": 1},
}
FORMAT_ORDER = ["fp4_e2m1", "fp4_e1m2", "fp8_e4m3", "fp8_e5m2", "fp8_e3m4"]
FMT_CODE = {name: i for i, name in enumerate(FORMAT_ORDER)}  # shader ids 0..4


def _round_ties_even(scaled):
    floor = math.floor(scaled)
    frac = scaled - floor
    if frac > 0.5 or (frac == 0.5 and floor % 2 == 1):
        floor += 1
    return int(floor)


def _params(cand):
    exp = cand["exponent"]
    return {
        "name": cand["name"], "exponent": exp, "mantissa": cand["mantissa"],
        "sign": cand.get("sign", 1), "bias": cand.get("bias", 2 ** (exp - 1) - 1),
        "subnormals": cand.get("subnormals", True),
        "overflow": cand.get("overflow", "inf"),
        "top_field": cand.get("top_field", "reserved"),
    }


def _max_unbiased(p):
    top = 2 ** p["exponent"] - (2 if p["top_field"] == "reserved" else 1)
    return top - p["bias"]


def max_finite(cand):
    p = _params(cand)
    max_unbiased = _max_unbiased(p)
    if p["top_field"] == "fn":
        return (1.0 + (2 ** p["mantissa"] - 2) / 2.0 ** p["mantissa"]) * 2.0 ** max_unbiased
    return (2.0 - 2.0 ** (-p["mantissa"])) * 2.0 ** max_unbiased


def quantize_one(value, cand):
    """Verbatim-semantics copy of format_simulator.quantize_one."""
    p = _params(cand)
    x = float(value)
    if math.isnan(x):
        return float("nan")
    if p["sign"] == 0 and x < 0:
        raise ValueError("unsigned candidate cannot hold negatives")
    if math.isinf(x):
        return x
    if x == 0.0:
        return 0.0
    sign = -1.0 if x < 0 else 1.0
    ax = abs(x)
    bias, mant = p["bias"], p["mantissa"]
    max_unbiased = _max_unbiased(p)
    min_norm_unbiased = 1 - bias
    mf, me = math.frexp(ax)
    unbiased = me - 1

    def overflow_result():
        if p["overflow"] == "clamp":
            return sign * max_finite(cand)
        return sign * float("inf")

    if unbiased > max_unbiased:
        return overflow_result()
    if unbiased >= min_norm_unbiased:
        frac = mf * 2.0 - 1.0
        q = _round_ties_even(frac * 2.0 ** mant)
        if q >= 2 ** mant:
            q = 0
            unbiased += 1
            if unbiased > max_unbiased:
                return overflow_result()
        if p["top_field"] == "fn" and unbiased == max_unbiased and q >= 2 ** mant - 1:
            return sign * max_finite(cand)
        return sign * (1.0 + q / 2.0 ** mant) * 2.0 ** unbiased
    if not p["subnormals"]:
        if ax < 2.0 ** min_norm_unbiased - 2.0 ** (min_norm_unbiased - mant - 1):
            return 0.0
        return sign * 2.0 ** min_norm_unbiased
    step = 2.0 ** (min_norm_unbiased - mant)
    q = _round_ties_even(ax / step)
    if q == 0:
        return 0.0
    return sign * q * step


def decode_pattern(cand, code):
    """Decode one bit pattern (sign in the top bit of the format width)."""
    p = _params(cand)
    e, m = p["exponent"], p["mantissa"]
    total = 1 + e + m
    sign = -1.0 if (code >> (total - 1)) & 1 else 1.0
    efield = (code >> m) & (2 ** e - 1)
    mfield = code & (2 ** m - 1)
    top = 2 ** e - 1
    if p["top_field"] == "reserved" and efield == top:
        return sign * float("inf") if mfield == 0 else float("nan")
    if p["top_field"] == "fn" and efield == top and mfield == 2 ** m - 1:
        return float("nan")
    if efield == 0:
        return sign * (mfield / 2.0 ** m) * 2.0 ** (1 - p["bias"])
    return sign * (1.0 + mfield / 2.0 ** m) * 2.0 ** (efield - p["bias"])


def _decode_pattern_packed(cand, code):
    """Decoder used for encoding: identical to decode_pattern except
    fp4_e1m2's top field decodes numerically (see module docstring)."""
    if cand["name"] == "fp4_e1m2":
        p = _params(cand)
        m = p["mantissa"]
        sign = -1.0 if (code >> (1 + p["exponent"] + m - 1)) & 1 else 1.0
        efield = (code >> m) & (2 ** p["exponent"] - 1)
        mfield = code & (2 ** m - 1)
        if efield == 0:
            return sign * (mfield / 2.0 ** m) * 2.0 ** (1 - p["bias"])
        return sign * (1.0 + mfield / 2.0 ** m) * 2.0 ** (efield - p["bias"])
    return decode_pattern(cand, code)


def build_encoder(cand):
    """Return (encode_fn, table) where table maps pattern -> value as the
    packed decoder sees it. encode_fn maps a quantized float to a pattern."""
    total = 1 + cand["exponent"] + cand["mantissa"]
    table = {code: _decode_pattern_packed(cand, code) for code in range(2 ** total)}
    by_value = {}
    for code, val in table.items():
        if math.isnan(val):
            continue
        key = (val, math.copysign(1.0, val))
        by_value.setdefault(key, code)
    # +0.0 and -0.0 compare equal; keep both sign keys (setdefault above
    # already keyed on the sign of the decoded value).

    def encode(qval):
        key = (qval, math.copysign(1.0, qval))
        if key in by_value:
            return by_value[key]
        # -0.0 from quantize_one is returned as +0.0 (it returns literal
        # 0.0), so a bare 0.0 key must exist:
        if qval == 0.0 and (0.0, 1.0) in by_value:
            return by_value[(0.0, 1.0)]
        raise KeyError(f"no pattern decodes to {qval!r} for {cand['name']}")

    return encode, table


def quantize_array_np(values, cand):
    """Vectorized numpy twin of quantize_one (same structure as the repo's
    _quantize_array). Validated locally to agree exactly with quantize_one
    on the sim set plus boundary stress values."""
    import numpy as np
    p = _params(cand)
    x = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(x)
    out[np.isnan(x)] = np.nan
    finite = np.isfinite(x)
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
    maxfin = max_finite(cand)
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


def format_metrics(orig, quant):
    """The simulator's headline metrics over finite-covered values."""
    import numpy as np
    o = np.asarray(orig, dtype=np.float64)
    q = np.asarray(quant, dtype=np.float64)
    covered = np.isfinite(o) & np.isfinite(q)
    overflowed = int(np.sum(np.isfinite(o) & np.isinf(q)))
    oc, qc = o[covered], q[covered]
    if oc.size == 0:
        return {"rel_rms_error": None, "rms_error": None, "snr_db": None,
                "exact_fraction": None, "overflow_count": overflowed,
                "covered": 0}
    err = np.abs(qc - oc)
    rms = float(np.sqrt(np.mean(err * err)))
    anchor = float(np.sqrt(np.mean(oc * oc)))
    return {
        "rel_rms_error": (rms / anchor) if anchor else None,
        "rms_error": rms,
        "snr_db": (20.0 * math.log10(anchor / rms)) if rms else None,
        "exact_fraction": float(np.mean(err == 0.0)),
        "overflow_count": overflowed,
        "covered": int(oc.size),
    }


def sim_value_sets():
    """The exact value sets of sim_new_types.py (same seed, same order),
    split into the three graded subsets."""
    import random
    rng = random.Random(20261226)
    house = [math.pi, 1.1, -0.3, 100.0, 0.007, 2.0]
    small = [rng.gauss(0.0, 0.05) for _ in range(4000)]
    unit = [rng.gauss(0.0, 1.0) for _ in range(4000)]
    wide = [rng.uniform(-300.0, 300.0) for _ in range(500)]
    return {"house+unit": house + unit, "weight_small": small, "wide": wide}


def dot_anchor(a_vals, b_vals):
    return math.fsum(x * y for x, y in zip(a_vals, b_vals))
