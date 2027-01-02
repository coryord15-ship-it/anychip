"""test_winners.py - proves each rule in winners.py is enforced and
that the enforced path reproduces the measured winner numbers.

Run: python3 test_winners.py  (stdlib + numpy only)
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import winners  # noqa: E402

PASS = []


def check(name, fn):
    fn()
    PASS.append(name)
    print(f"PASS {name}", flush=True)


def rel_rms(orig, quant):
    o = np.asarray(orig, dtype=np.float64)
    q = np.asarray(quant, dtype=np.float64)
    return float(np.sqrt(np.mean((q - o) ** 2)) / np.sqrt(np.mean(o ** 2)))


def t_fp8_pick():
    assert winners.pick_fp8()["name"] == "fp8_e4m3"
    reg = json.load(open(os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "winners.json")))
    ev = {w["id"]: w for w in reg["winners"]}
    rr = ev["fp8_pick_e4m3"]["evidence"]["rel_rms"]
    assert rr["fp8_e4m3"] < rr["fp8_e5m2"] < rr["fp8_e3m4"]


def t_fp4_bare_forbidden():
    w = np.random.default_rng(1).standard_normal(4096) * 0.027
    try:
        winners.quantize_weights(w, "fp4_e2m1")
    except winners.RuleViolation:
        pass
    else:
        raise AssertionError("bare fp4 was not refused")
    # bare fp4 (no scales) really is a collapse on weight-scale data
    from fmtquant import FORMATS, quantize_array_np
    bare_q = quantize_array_np(w, FORMATS["fp4_e2m1"])
    assert rel_rms(w, bare_q) > 0.9, rel_rms(w, bare_q)


def t_fp4_blocked_works():
    w = np.random.default_rng(1).standard_normal(4096) * 0.027
    q, scales = winners.quantize_weights(w, "fp4_e2m1", block_size=32)
    assert scales is not None and len(scales) == 128
    err = rel_rms(w, q)
    assert err < 0.35, err  # vs 0.999 bare: per-block scales rescue fp4


def t_accumulator_rule():
    for bad in ("fp16", "bf16", "float16"):
        try:
            winners.check_accumulator(bad)
        except winners.RuleViolation:
            pass
        else:
            raise AssertionError(f"accumulator {bad} was not refused")
    assert winners.check_accumulator("fp32") == "fp32"
    try:
        winners.safe_dot([1.0, 2.0], [3.0, 4.0], accumulate="fp16")
    except winners.RuleViolation:
        pass
    else:
        raise AssertionError("safe_dot allowed fp16 accumulation")


def t_int2_percentile_beats_max():
    rng = random.Random(20261226)
    w = np.array([rng.gauss(0, 1) for _ in range(2048)])
    q_p, _ = winners.quantize_int2_percentile(w, 99.0)
    scale_max = np.max(np.abs(w)) / 2.0
    q_m = np.clip(np.round(w / scale_max), -2, 1) * scale_max
    assert rel_rms(w, q_p) < rel_rms(w, q_m)
    # and lands near the measured retest numbers (0.401 vs 0.627)
    assert abs(rel_rms(w, q_p) - 0.401) < 0.01, rel_rms(w, q_p)
    assert abs(rel_rms(w, q_m) - 0.627) < 0.01, rel_rms(w, q_m)


def t_split3_exact_for_fp32():
    w = (np.random.default_rng(5).standard_normal(8192)
         * 0.05).astype(np.float32)
    rec = winners.reconstruct3(winners.split3(w))
    assert rel_rms(w.astype(np.float64), rec) < 1e-6


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "vulkan_batchA"))
    check("fp8_pick_is_e4m3", t_fp8_pick)
    check("fp4_bare_forbidden", t_fp4_bare_forbidden)
    check("fp4_blocked_works", t_fp4_blocked_works)
    check("accumulator_rule_enforced", t_accumulator_rule)
    check("int2_percentile_beats_max", t_int2_percentile_beats_max)
    check("split3_exact_for_fp32", t_split3_exact_for_fp32)
    print(f"ALL {len(PASS)} WINNER TESTS PASSED")
