#!/usr/bin/env python3
"""Tests for type_sweep.py (type-design kit, component 3)."""
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import format_simulator as fs
import type_sweep as ts

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL: {label}")


def test_type_sweep_end_to_end():
    FP16 = {"name": "fp16-like", "exponent": 5, "mantissa": 10}
    BF16 = {"name": "bf16-like", "exponent": 8, "mantissa": 7}
    FP32 = {"name": "fp32-like", "exponent": 8, "mantissa": 23}
    VALUES = [math.pi, 1.1, -0.3, 100.0, 0.007, 2.0]

    # Ranking by rms, incumbents measured identically to candidates
    out = ts.run_sweep(VALUES, [FP16, FP32], incumbent_names=["bf16"])
    rows = {r["name"]: r for r in out["results"]}
    check("fp32-like lowest rms ranks first", out["results"][0]["name"] == "fp32-like"
          and out["results"][0]["rank"] == 1 and out["winner"] == "fp32-like")
    check("incumbent source labelled", rows["bf16"]["source"] == "registry"
          and rows["fp16-like"]["source"] == "candidate")
    check("rms matches simulator exactly", rows["fp16-like"]["rms_error"]
          == fs.simulate(VALUES, FP16)["rms_error"])
    check("error_per_bit is rms/bits", rows["fp16-like"]["error_per_bit"]
          == rows["fp16-like"]["rms_error"] / 16)
    check("profile rides along", out["profile"]["count"] == len(VALUES)
          and out["profile"]["finite_count"] == len(VALUES))
    check("ranks are 1..n in order", [r["rank"] for r in out["results"]] == [1, 2, 3])

    # Tie on zero error: fewer bits wins, then name
    out = ts.run_sweep([1.0, 2.0, 4.0], [FP32, FP16])
    check("exact tie broken by fewer bits", out["results"][0]["name"] == "fp16-like"
          and out["results"][0]["rms_error"] == 0.0)
    out = ts.run_sweep([1.0], [{"name": "b-e5m10", "exponent": 5, "mantissa": 10},
                               {"name": "a-e5m10", "exponent": 5, "mantissa": 10}])
    check("full tie broken by name", out["results"][0]["name"] == "a-e5m10")

    # Pareto frontier: fp16 (16b, more error) and fp32 (32b, less error) are
    # both on it; bf16 (16b, worse than fp16 on these in-range values) is not
    out = ts.run_sweep(VALUES, [FP16, BF16, FP32])
    check("pareto holds fp16-like and fp32-like",
          "fp16-like" in out["pareto"] and "fp32-like" in out["pareto"])
    check("dominated bf16-like off pareto", "bf16-like" not in out["pareto"])
    prow = {r["name"]: r for r in out["results"]}
    check("pareto flags match names", all(prow[n]["pareto"] for n in out["pareto"]))

    # vs_incumbent: same-width comparison only, strict beat
    narrow = {"name": "house-e5m9", "exponent": 5, "mantissa": 9}
    out = ts.run_sweep(VALUES, [FP16, narrow], incumbent_names=["bf16"])
    rows = {r["name"]: r for r in out["results"]}
    check("same-width incumbent named", rows["fp16-like"]["vs_incumbent"]["incumbent"] == "bf16")
    check("fp16-like beats bf16 on these values",
          rows["fp16-like"]["vs_incumbent"]["beats_incumbent"] is True)
    check("15-bit candidate has no same-width incumbent",
          rows["house-e5m9"]["vs_incumbent"] is None)
    check("incumbent row itself has no vs_incumbent", rows["bf16"]["vs_incumbent"] is None)
    worse = {"name": "house-e8m7", "exponent": 8, "mantissa": 7}
    out = ts.run_sweep([math.pi], [worse], incumbent_names=["bf16"])
    wrow = {r["name"]: r for r in out["results"]}["house-e8m7"]
    check("identical layout does not beat incumbent (strict)",
          wrow["vs_incumbent"]["beats_incumbent"] is False)

    # Overflow: counted and visible; all-overflow entry is unranked, never winner
    out = ts.run_sweep([70000.0], [FP16])
    r = out["results"][0]
    check("all-overflow unranked", r["rank"] is None and r["rms_error"] is None
          and r["error_per_bit"] is None and r["overflow_count"] == 1
          and out["winner"] is None and out["pareto"] == [])
    out = ts.run_sweep([70000.0, 1.0], [FP16])
    check("partial overflow still ranked with count visible",
          out["results"][0]["rank"] == 1 and out["results"][0]["overflow_count"] == 1)

    # Deterministic
    check("deterministic", ts.run_sweep(VALUES, [FP16, FP32], ["bf16"])
          == ts.run_sweep(VALUES, [FP16, FP32], ["bf16"]))

    # Refusals, never guesses
    for fn, label in [
            (lambda: ts.run_sweep([], [FP16]), "empty values refuse"),
            (lambda: ts.run_sweep(VALUES, []), "no candidate or incumbent refuses"),
            (lambda: ts.run_sweep(VALUES, [FP16, FP16]), "duplicate candidates refuse"),
            (lambda: ts.run_sweep(VALUES, [{"name": "bf16", "exponent": 8, "mantissa": 7}],
                                  ["bf16"]), "candidate/incumbent name clash refuses"),
            (lambda: ts.run_sweep(VALUES, [{"name": "x", "exponent": 0, "mantissa": 1}]),
             "invalid candidate refuses"),
            (lambda: ts.run_sweep(VALUES, [], ["int8"]), "non-float incumbent refuses"),
            (lambda: ts.run_sweep(VALUES, [], ["no-such-type"]), "absent incumbent refuses")]:
        try:
            fn()
            check(label, False)
        except ValueError:
            check(label, True)

    # Default incumbents: every simulatable published binary float, no others
    names = ts.default_incumbent_names()
    check("default incumbents include fp16/bf16/fp32",
          all(n in names for n in ("fp16", "bf16", "fp32")))
    check("default incumbents exclude int8", "int8" not in names)
    check("every default incumbent validates for the simulator",
          all(not fs.validate_candidate(fs.candidate_from_registry(n)) for n in names))
    out = ts.run_sweep(VALUES, [FP16], incumbent_names=names)
    check("sweep over all default incumbents runs",
          len(out["results"]) == 1 + len(names))

    # Experimental candidates file loads into a sweep (registry untouched)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"candidates": [{"name": "house-e4m3", "exponent": 4, "mantissa": 3}]}, fh)
        path = fh.name
    out = ts.run_sweep(VALUES, fs.load_candidates(path), incumbent_names=["fp16"])
    os.unlink(path)
    rows = {r["name"]: r for r in out["results"]}
    check("house candidate swept vs fp16 incumbent",
          rows["house-e4m3"]["bits_per_element"] == 8
          and rows["house-e4m3"]["vs_incumbent"] is None  # no 8-bit incumbent named
          and rows["fp16"]["source"] == "registry")

    print(f"type_sweep: {PASS} passed, {FAIL} failed")
    assert FAIL == 0, f"{FAIL} check(s) failed"


if __name__ == "__main__":
    try:
        test_type_sweep_end_to_end()
    except AssertionError as e:
        print(e)
        sys.exit(1)
    sys.exit(0)
