#!/usr/bin/env python3
"""Tests for format_simulator.py (type-design kit, component 2)."""
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import format_simulator as fs

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL: {label}")


FP16 = {"name": "fp16-like", "exponent": 5, "mantissa": 10}
BF16 = {"name": "bf16-like", "exponent": 8, "mantissa": 7}
FP32 = {"name": "fp32-like", "exponent": 8, "mantissa": 23}


def test_format_simulator_end_to_end():
    # Known published values (IEEE 754)
    check("fp16 max finite", fs.max_finite(FP16) == 65504.0)
    check("fp16 min normal", fs.min_normal(FP16) == 2.0 ** -14)
    check("bits", fs.bits_per_element(FP16) == 16 and fs.bits_per_element(BF16) == 16
          and fs.bits_per_element(FP32) == 32)
    check("1.0 exact in fp16", fs.quantize_one(1.0, FP16) == 1.0)
    check("pi in fp16", fs.quantize_one(math.pi, FP16) == 3.140625)
    check("pi in bf16", fs.quantize_one(math.pi, BF16) == 3.140625)
    check("1.1 in fp32 layout", fs.quantize_one(1.1, FP32) == 1.100000023841858)
    check("sign preserved", fs.quantize_one(-math.pi, FP16) == -3.140625)
    check("zero preserved", fs.quantize_one(0.0, FP16) == 0.0)
    check("inf/nan preserved", math.isinf(fs.quantize_one(float("inf"), FP16))
          and math.isnan(fs.quantize_one(float("nan"), FP16)))

    # Ties to even: 1 + 2^-11 is exactly between 1.0 and 1+2^-10 in fp16 -> 1.0;
    # 1 + 3*2^-11 is between 1+2^-10 and 1+2^-9 -> rounds to 1+2^-9 (even step 2)
    check("tie to even down", fs.quantize_one(1.0 + 2.0 ** -11, FP16) == 1.0)
    check("tie to even up", fs.quantize_one(1.0 + 3.0 * 2.0 ** -11, FP16) == 1.0 + 2.0 ** -9)

    # Overflow: inf mode vs clamp mode
    check("overflow to inf", math.isinf(fs.quantize_one(70000.0, FP16)))
    clamp = dict(FP16, overflow="clamp")
    check("overflow clamps", fs.quantize_one(70000.0, clamp) == 65504.0)
    check("65504 exact, no overflow", fs.quantize_one(65504.0, FP16) == 65504.0)

    # Subnormals: fp16 smallest subnormal is 2^-24
    check("min subnormal exact", fs.quantize_one(2.0 ** -24, FP16) == 2.0 ** -24)
    check("half of min subnormal ties to zero", fs.quantize_one(2.0 ** -25, FP16) == 0.0)
    check("1.5x min subnormal ties to 2 steps", fs.quantize_one(3.0 * 2.0 ** -25, FP16) == 2.0 ** -23)
    no_sub = dict(FP16, subnormals=False)
    check("no-subnormal flushes", fs.quantize_one(2.0 ** -20, no_sub) == 0.0)
    check("no-subnormal keeps normal", fs.quantize_one(2.0 ** -14, no_sub) == 2.0 ** -14)

    # simulate(): error vs anchor
    r = fs.simulate([1.0, 2.0, 4.0], FP16)
    check("exact set zero error", r["max_abs_error"] == 0.0 and r["exact_count"] == 3
          and r["rms_error"] == 0.0)
    r = fs.simulate([math.pi], FP16)
    check("pi error", abs(r["max_abs_error"] - abs(math.pi - 3.140625)) < 1e-15
          and r["exact_count"] == 0)
    r = fs.simulate([70000.0, 1.0], FP16)
    check("overflow counted, excluded from error", r["overflow_count"] == 1
          and r["max_abs_error"] == 0.0)
    r = fs.simulate([70000.0], clamp)
    check("clamp error is finite and counted", r["overflow_count"] == 0
          and r["max_abs_error"] == 70000.0 - 65504.0)
    r = fs.simulate([2.0 ** -25, 2.0 ** -24], FP16)
    check("underflow + subnormal counted", r["underflow_to_zero_count"] == 1
          and r["subnormal_count"] == 1)
    r = fs.simulate([float("inf"), float("nan")], FP16)
    check("nonfinite excluded, stats None", r["finite_count"] == 0 and r["max_abs_error"] is None)
    check("deterministic", fs.simulate([0.1, -3.3, 123.0], BF16)
          == fs.simulate([0.1, -3.3, 123.0], BF16))

    # Validation refuses, never guesses
    for bad, label in [({"exponent": 5, "mantissa": 10}, "missing name"),
                       ({"name": "x", "exponent": 0, "mantissa": 10}, "exponent 0"),
                       ({"name": "x", "exponent": 5, "mantissa": -1}, "mantissa -1"),
                       ({"name": "x", "exponent": 5, "mantissa": 10, "overflow": "boom"},
                        "bad overflow mode"),
                       ({"name": "x", "exponent": 40, "mantissa": 40}, "over 64 bits")]:
        try:
            fs.quantize_one(1.0, bad)
            check(f"validation refuses {label}", False)
        except ValueError:
            check(f"validation refuses {label}", True)
    try:
        fs.quantize_one(-1.0, {"name": "u", "exponent": 5, "mantissa": 10, "sign": 0})
        check("unsigned rejects negative", False)
    except ValueError:
        check("unsigned rejects negative", True)

    # Registry integration: published layouts reproduce the same known answers
    for reg_name, layout in [("fp16", FP16), ("bf16", BF16), ("fp32", FP32)]:
        cand = fs.candidate_from_registry(reg_name)
        check(f"registry {reg_name} layout", cand["exponent"] == layout["exponent"]
              and cand["mantissa"] == layout["mantissa"])
    check("registry pi via fp16", fs.quantize_one(math.pi, fs.candidate_from_registry("fp16")) == 3.140625)
    try:
        fs.candidate_from_registry("int8")
        check("registry non-float refuses", False)
    except ValueError:
        check("registry non-float refuses", True)
    try:
        fs.candidate_from_registry("no-such-type")
        check("registry missing refuses", False)
    except ValueError:
        check("registry missing refuses", True)

    # Experimental candidates file: separate from the published registry
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"candidates": [{"name": "house-e4m3", "exponent": 4, "mantissa": 3},
                                  {"name": "house-e5m2", "exponent": 5, "mantissa": 2}]}, fh)
        path = fh.name
    cands = fs.load_candidates(path)
    check("experimental file loads", [c["name"] for c in cands] == ["house-e4m3", "house-e5m2"])
    check("house e4m3 bits", fs.bits_per_element(cands[0]) == 8)
    os.unlink(path)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump([{"name": "dup", "exponent": 4, "mantissa": 3},
                   {"name": "dup", "exponent": 5, "mantissa": 2}], fh)
        path = fh.name
    try:
        fs.load_candidates(path)
        check("duplicate candidate names refuse", False)
    except ValueError:
        check("duplicate candidate names refuse", True)
    os.unlink(path)

    print(f"format_simulator: {PASS} passed, {FAIL} failed")
    assert FAIL == 0, f"{FAIL} check(s) failed"


if __name__ == "__main__":
    try:
        test_format_simulator_end_to_end()
    except AssertionError:
        sys.exit(1)
    sys.exit(0)
