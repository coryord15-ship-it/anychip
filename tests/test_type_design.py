#!/usr/bin/env python3
"""Tests for the type-design kit as a whole (Dec 12, 2026): the
profiler extensions, the format_simulator spec machinery (int and
block formats, registry-true FP8 semantics, SNR / relative-RMS /
exact-fraction metrics), and an end-to-end sweep where candidates
must beat real incumbents in the same table. Assertions state only
the order the math guarantees, never a wished-for result."""
import hashlib
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

import dtype_registry as dr
import format_simulator as fs
import type_profiler as tp
import type_sweep as ts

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


def test_type_design_end_to_end():
    REGISTRY_MD5_BEFORE = hashlib.md5(
        open(dr.DEFAULT_PATH, "rb").read()).hexdigest()

    # --- Simulator round-trips: exact types decode exactly ---
    fp32 = fs.candidate_from_registry("fp32")
    vals = [0.0, 1.0, -2.5, 0.5, 65536.0, 2.0 ** -20, -0.125]
    r = fs.simulate_spec(vals, fp32)
    check("fp32 sim exact on fp32-representable values",
          r["rms_error"] == 0.0 and r["exact_fraction"] == 1.0
          and r["snr_db"] == float("inf"))
    r = fs.simulate_spec([math.pi], fs.candidate_from_registry("fp16"))
    check("fp16 sim of pi: snr finite and sane", r["snr_db"] is not None
          and 40.0 < r["snr_db"] < 80.0 and r["exact_fraction"] == 0.0)

    # --- Known published values, from the registry's own anatomy ---
    check("fp8_e4m3 max is 448", fs.max_finite(fs.candidate_from_registry("fp8_e4m3")) == 448.0)
    check("fp8_e4m3 saturates, never inf",
          fs.quantize_one(500.0, fs.candidate_from_registry("fp8_e4m3")) == 448.0)
    check("fp8_e5m2 max is 57344", fs.max_finite(fs.candidate_from_registry("fp8_e5m2")) == 57344.0)
    check("fp8_e4m3_fnuz max is 240 (bias 8)",
          fs.max_finite(fs.candidate_from_registry("fp8_e4m3_fnuz")) == 240.0)
    # bf16 keeps fp32's exponent RANGE: same top binade, coarser last step.
    bf16_max = fs.max_finite(fs.candidate_from_registry("bf16"))
    fp32_max = fs.max_finite(fp32)
    check("bf16 range is fp32's range (same top binade)",
          math.floor(math.log2(bf16_max)) == math.floor(math.log2(fp32_max)) == 127
          and 0.99 < bf16_max / fp32_max < 1.0)

    # --- Vectorized block quantizer agrees with the scalar reference ---
    rng = np.random.default_rng(7)
    probe = list(rng.normal(0, 3, 400)) + [0.0, 448.0, -448.0, 500.0, 2.0 ** -24]
    for lname in ("fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "fp4_e2m1", "fp8_e4m3_fnuz"):
        lay = fs.candidate_from_registry(lname)
        vec = fs._quantize_array(probe, lay)
        sca = [fs.quantize_one(v, lay) for v in probe]
        check(f"vectorized == scalar for {lname}",
              all((math.isnan(a) and math.isnan(b)) or a == b for a, b in zip(vec, sca)))

    # --- Int quantization: symmetric per-tensor ---
    int8 = {"kind": "int", "name": "int8", "bits": 8, "signed": True}
    int4 = {"kind": "int", "name": "int4", "bits": 4, "signed": True}
    r = fs.simulate_spec([-1.0, 1.0, 0.5], int8)
    check("int8 endpoints exact (scale = amax/127)",
          fs.quantize_spec([-1.0, 1.0], int8) == [-1.0, 1.0])
    check("int8 bits per value carries the fp32 scale",
          close(r["bits_per_value"], 8 + 32.0 / 3, tol=1e-9))
    # INT4 symmetric range: codes stop at +/-7, so with amax 1.0 the step
    # is 1/7 and every decoded value is a multiple of 1/7 within [-1, 1].
    dec = fs.quantize_spec([-1.0, -0.5, 0.0, 0.3, 1.0], int4)
    check("int4 decoded values are 1/7 steps inside [-1, 1]",
          all(abs(d) <= 1.0 and close(d * 7, round(d * 7), tol=1e-9) for d in dec))
    check("int4 max code is 7, not 8", fs.quantize_spec([1.0], int4) == [1.0]
          and fs._int_codes(np.array([1.0]), 4, True)[0][0] == 1.0)

    # --- Block formats: MXFP4 from the registry's own anatomy ---
    _, inc_specs = ts.brief_incumbents()
    mxfp4 = next(s for s in inc_specs if s["name"] == "mxfp4")
    mxint8 = next(s for s in inc_specs if s["name"] == "mxint8")
    check("mxfp4 true cost is 4.25 bits/value",
          close(fs.spec_bits_per_value(mxfp4, 3200), 4.25, tol=1e-12))
    check("mxint8 true cost is 8.25 bits/value",
          close(fs.spec_bits_per_value(mxint8, 3200), 8.25, tol=1e-12))
    # A shared scale is what makes 4-bit elements survive a wide range:
    # bare fp4 saturates at 6, the block format follows the data.
    wide = [2.0 ** k for k in range(-6, 7)] * 8
    bare = fs.simulate_spec(wide, fs.candidate_from_registry("fp4_e2m1"))
    blk = fs.simulate_spec(wide, mxfp4)
    check("block scaling beats bare fp4 on wide-range data",
          blk["rms_error"] < bare["rms_error"])
    check("e8m0 scale is a power of two at least the ideal",
          fs._scale_at_least(3.0, "e8m0") == 4.0
          and fs._scale_at_least(0.3, "e8m0") == 0.5
          and fs._scale_at_least(1.0, "e8m0") == 1.0)

    # --- Spec validation refuses, never guesses ---
    for bad, label in [({"kind": "block", "name": "x", "element": {"exponent": 2, "mantissa": 1},
                         "block_size": 1, "scale": "e8m0"}, "block_size 1"),
                       ({"kind": "block", "name": "x", "element": {"exponent": 2, "mantissa": 1},
                         "block_size": 32, "scale": "magic"}, "unknown scale kind"),
                       ({"kind": "int", "name": "x", "bits": 0}, "int bits 0"),
                       ({"kind": "wat", "name": "x"}, "unknown kind")]:
        check(f"spec validation refuses {label}", fs.validate_spec(bad) != [])
    try:
        fs.simulate_spec([float("inf")], int8)
        check("int sim refuses non-finite", False)
    except ValueError:
        check("int sim refuses non-finite", True)

    # --- Profiler: constructed array, known percentiles (nearest-rank) ---
    arr = [float(i) for i in range(10000)]
    p = tp.profile(arr)
    check("arange p50 signed", p["p50"] == 4999.0)
    check("arange abs p99", p["abs_p99"] == 9899.0)
    check("arange zero fraction", p["zero_fraction"] == 0.0001)
    check("profile is deterministic on the big array", tp.profile(arr) == p)

    # --- End-to-end sweep: wide-range gaussian, incumbents in the table ---
    rng = np.random.default_rng(0)
    tensor = list(rng.normal(0.0, 8.0, 4096))
    space = ts.build_candidate_space(tensor)
    names, specs = ts.brief_incumbents()
    out = ts.run_sweep(tensor, space["candidates"], names, specs)
    rows = {r["name"]: r for r in out["results"]}
    for inc in ("fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "int8", "int4",
                "mxfp4", "mxint8"):
        check(f"incumbent in table: {inc}", inc in rows and rows[inc]["source"] == "registry")
    # The order the math guarantees: 11 mantissa bits over a shared range
    # beat 4, at more bits - fp16's relative RMS error is below E4M3's.
    check("fp16 beats fp8_e4m3 on wide-range gaussian (rel rms)",
          rows["fp16"]["rel_rms_error"] < rows["fp8_e4m3"]["rel_rms_error"])
    check("fp32 beats everything at 32 bits", rows["fp32"]["rank"] == 1)
    check("mxfp4 row priced at 4.25 bits/value", close(rows["mxfp4"]["bits_per_value"], 4.25))
    check("block candidates present at ~4.5 bits/value",
          any(r["source"] == "candidate" and 4.0 <= r["bits_per_value"] <= 5.0
              for r in out["results"]))
    check("pareto frontier non-empty and ranked",
          bool(out["pareto"]) and all(rows[n]["pareto"] for n in out["pareto"]))
    check("candidate space picked real elements",
          space["selection"]["best_8bit_element"].startswith("f8_")
          and space["selection"]["best_4bit_element"].startswith("f4_"))

    # --- House types: written only when asked, registry untouched ---
    with tempfile.TemporaryDirectory() as td:
        house_path = os.path.join(td, "house_types.json")
        entry = ts.write_house_type(out, path=house_path,
                                    dataset_note="SYNTHETIC test tensor")
        check("house entry carries the status line",
              entry["status"] == "experimental — house type, not published")
        check("house entry carries spec + scores",
              "scores" in entry and entry["scores"]["rms_error"] == rows[entry["name"]]["rms_error"])
        loaded = ts.load_house_types(house_path)
        check("house file loads back", [e["name"] for e in loaded] == [entry["name"]])
        try:
            ts.write_house_type(out, path=house_path)
            check("duplicate house write refuses", False)
        except ValueError:
            check("duplicate house write refuses", True)
    check("published registry untouched by the kit",
          hashlib.md5(open(dr.DEFAULT_PATH, "rb").read()).hexdigest() == REGISTRY_MD5_BEFORE)

    print(f"type_design: {PASS} passed, {FAIL} failed")
    assert FAIL == 0, f"{FAIL} check(s) failed"


if __name__ == "__main__":
    try:
        test_type_design_end_to_end()
    except AssertionError as e:
        print(e)
        sys.exit(1)
    sys.exit(0)
