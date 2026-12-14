#!/usr/bin/env python3
"""Tests for type_profiler.py (type-design kit, component 1)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import type_profiler as tp

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL: {label}")


def close(a, b, tol=1e-12):
    return a is not None and abs(a - b) <= tol


def test_type_profiler_end_to_end():
    # Basic stats on a known set
    p = tp.profile([1.0, 2.0, 3.0, 4.0])
    check("count", p["count"] == 4 and p["finite_count"] == 4)
    check("min/max", p["min"] == 1.0 and p["max"] == 4.0)
    check("mean", close(p["mean"], 2.5))
    check("stdev population", close(p["stdev"], 1.118033988749895))
    check("abs_max", p["abs_max"] == 4.0)
    check("abs p50 nearest-rank", p["abs_p50"] == 2.0)
    check("abs p90 nearest-rank", p["abs_p90"] == 4.0)
    check("no zeros/nonfinite", p["zero_count"] == 0 and p["inf_count"] == 0 and p["nan_count"] == 0)

    # Exponents: 1.0 = 0.5*2^1, 2.0 = 0.5*2^2, 4.0 = 0.5*2^3
    check("exponent range", p["exponent_min"] == 1 and p["exponent_max"] == 3)
    check("exponent histogram", p["exponent_histogram"] == {"1": 1, "2": 2, "3": 1})

    # Zeros counted, excluded from exponent stats
    p = tp.profile([0.0, 0.0, 8.0])
    check("zeros counted", p["zero_count"] == 2)
    check("exponent from nonzero only", p["exponent_min"] == 4 and p["exponent_max"] == 4)

    # Non-finite counted and excluded from finite stats
    p = tp.profile([1.0, float("inf"), float("-inf"), float("nan")])
    check("inf/nan counted", p["inf_count"] == 2 and p["nan_count"] == 1)
    check("finite stats exclude nonfinite", p["finite_count"] == 1 and p["mean"] == 1.0)

    # Empty / all-nonfinite: stats stay None, never guessed
    p = tp.profile([])
    check("empty -> None stats", p["count"] == 0 and p["mean"] is None and p["exponent_min"] is None)
    p = tp.profile([float("nan")])
    check("all-nan -> None stats", p["finite_count"] == 0 and p["abs_max"] is None)

    # fp16 range pressure anchors
    p = tp.profile([70000.0, 1.0])
    check("frac > fp16 max", close(p["frac_abs_gt_fp16_max"], 0.5))
    p = tp.profile([2.0 ** -20, 1.0])
    check("frac < fp16 min normal (nonzero only)", close(p["frac_abs_lt_fp16_min_normal"], 0.5))
    p = tp.profile([0.0, 1.0])
    check("zeros excluded from lt-min-normal fraction", close(p["frac_abs_lt_fp16_min_normal"], 0.0))

    # Determinism + JSON wrapper shapes
    vals = [0.125, -3.5, 42.0, 0.0, 1e-6]
    check("deterministic", tp.profile(vals) == tp.profile(vals))
    check("json flat list", tp.profile_json(vals) == tp.profile(vals))
    check("json values dict", tp.profile_json({"values": vals}) == tp.profile(vals))
    try:
        tp.profile_json({"nope": 1})
        check("json bad shape raises", False)
    except ValueError:
        check("json bad shape raises", True)

    # --- Extensions: signed percentiles, zero fraction, range tax, loaders ---
    p = tp.profile([1.0, 2.0, 3.0, 4.0])
    check("signed p50 nearest-rank", p["p50"] == 2.0)
    check("signed p01 is the min", p["p01"] == 1.0)
    check("signed p999 is the max", p["p999"] == 4.0)
    p = tp.profile([0.0, 0.0, 8.0])
    check("zero_fraction", close(p["zero_fraction"], 2.0 / 3.0))

    # Range tax: 9999 values at 1.0, one at 1024 -> top 0.1% costs exactly 10 bits
    p = tp.profile([1.0] * 9999 + [1024.0])
    check("abs_p999 excludes the outlier", p["abs_p999"] == 1.0)
    check("range_tax_bits == 10", close(p["range_tax_bits"], 10.0, tol=1e-9))
    notes = tp.wasted_bits_notes(p)
    check("range tax note appears", any("Range tax" in n for n in notes))

    # Power-of-two buckets + binades spanned
    p = tp.profile([1.0, 2.0, 4.0])
    check("pow2 buckets", p["pow2_bucket_fractions"] == {"0": 1 / 3, "1": 1 / 3, "2": 1 / 3})
    check("binades_spanned", p["binades_spanned"] == 3)
    check("histogram text draws buckets", "2^0" in tp.histogram_text(p) and "2^2" in tp.histogram_text(p))

    # fp16-overflow note cites the anchor
    notes = tp.wasted_bits_notes(tp.profile([70000.0, 1.0]))
    check("fp16 overflow note", any("65504" in n for n in notes))

    # Loaders: .npy (float64 + int), raw float32 .bin, refusals
    import tempfile

    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        npy_path = os.path.join(td, "t.npy")
        np.save(npy_path, np.array([1.5, -2.5, 3.5], dtype=np.float64))
        arr = tp.load_tensor(npy_path)
        check("npy float64 loads", list(arr) == [1.5, -2.5, 3.5])
        int_path = os.path.join(td, "i.npy")
        np.save(int_path, np.array([1, 2, 3], dtype=np.int32))
        check("npy int loads as float", list(tp.load_tensor(int_path)) == [1.0, 2.0, 3.0])
        bin_path = os.path.join(td, "t.bin")
        np.array([0.5, 0.25], dtype="<f4").tofile(bin_path)
        check("bin float32 loads", list(tp.load_tensor(bin_path)) == [0.5, 0.25])
        try:
            tp.load_tensor(os.path.join(td, "t.csv"))
            check("unknown extension refused", False)
        except ValueError:
            check("unknown extension refused", True)
        bool_path = os.path.join(td, "b.npy")
        np.save(bool_path, np.array([True, False]))
        try:
            tp.load_tensor(bool_path)
            check("bool npy refused", False)
        except ValueError:
            check("bool npy refused", True)

    print(f"type_profiler: {PASS} passed, {FAIL} failed")
    assert FAIL == 0, f"{FAIL} check(s) failed"


if __name__ == "__main__":
    try:
        test_type_profiler_end_to_end()
    except AssertionError as e:
        print(e)
        sys.exit(1)
    sys.exit(0)
