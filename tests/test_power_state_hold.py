#!/usr/bin/env python3
"""Tests for power_state_hold.py and its registry candidate row.

The probe itself runs on the device box (ADL on Windows); what is
tested here is the registry row's shape and the grading arithmetic on
synthetic sample streams - the verdicts must follow the pre-registered
bars (mem >= 97% of max, core >= 90% of max) exactly.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dtype_registry as dr
import power_state_hold as psh

PASS = FAIL = 0


def check(label, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"FAIL: {label}")


def _samples(core, mem, power=250.0, act=99, n=40, period=2.0):
    return [{"t": i * period, "core_mhz": core, "mem_mhz": mem,
             "power_w": power, "activity_pct": act} for i in range(n)]


def test_power_state_hold_end_to_end():
    # Registry row
    data = dr.load_registry()
    check("registry validates clean with the new row",
          dr.validate(data) == [])
    entry = dr.lookup("power_state_hold")
    check("power_state_hold is registered", entry is not None)
    check("row is a candidate, not published",
          entry["status"] == "candidate_unmeasured")
    check("candidate source labeled candidate",
          entry["source"].startswith("candidate"))
    check("grading route is device_probe",
          entry["grading_route"] == "device_probe")
    check("alias resolves", dr.lookup("force_p2_check") is entry)

    # summarize: warmup samples are excluded from the sustained pool
    ramp = [{"t": 0.0, "core_mhz": 500.0, "mem_mhz": 1000.0,
             "power_w": 40.0, "activity_pct": 10}]
    s = psh.summarize(ramp + _samples(2900.0, 2500.0))
    check("sustained pool excludes warmup", s["n_sustained"] == 35)
    check("sustained core median", s["core_mhz"] == 2900.0)
    check("sustained mem median", s["mem_mhz"] == 2500.0)

    # HOLDS: both clocks at/near max
    g = psh.grade_device(psh.summarize(_samples(2900.0, 2500.0)),
                         2970, 2500, "spec")
    check("full clocks verdict HOLDS", g["verdict"] == "HOLDS")
    check("mem pct is 100", g["mem_pct_of_max"] == 100.0)
    check("no p2 signature when holding", g["p2_signature"] is False)

    # SAGS, P2 signature: memory pinned a step under max, core fine
    g = psh.grade_device(psh.summarize(_samples(2900.0, 2375.0)),
                         2970, 2500, "spec")
    check("mem at 95% verdict SAGS", g["verdict"] == "SAGS")
    check("mem pct is 95", abs(g["mem_pct_of_max"] - 95.0) < 1e-9)
    check("p2 signature flagged", g["p2_signature"] is True)
    check("core not flagged in p2 shape",
          "core_clock_below_max" not in g["flags"])

    # SAGS by core: memory fine, core well under max
    g = psh.grade_device(psh.summarize(_samples(2400.0, 2500.0)),
                         2970, 2500, "spec")
    check("core at ~81% verdict SAGS", g["verdict"] == "SAGS")
    check("p2 signature absent when core sags", g["p2_signature"] is False)
    check("core flag set", "core_clock_below_max" in g["flags"])

    # iGPU shape: no memory max exists - grade core only, say so
    g = psh.grade_device(psh.summarize(_samples(2150.0, None)),
                         2200, None, "spec")
    check("mem-less device can still HOLD", g["verdict"] == "HOLDS")
    check("mem pct is None when unmeasurable",
          g["mem_pct_of_max"] is None)
    check("unmeasurable mem is flagged, not hidden",
          "mem_clock_not_measurable" in g["flags"])

    # summarize carries temperature through (Jan 1, 2027 validity gate)
    warm = [{"t": 20.0 + i, "core_mhz": 3000.0, "mem_mhz": 2500.0,
             "power_w": 300.0, "activity_pct": 99, "temp_c": 70.0 + i}
            for i in range(5)]
    check("summarize reports median temp_c",
          psh.summarize(warm)["temp_c"] == 72.0)
    check("summarize temp_c is None when unmeasured",
          psh.summarize(_samples(3000.0, 2500.0))["temp_c"] is None)

    # Linux reader: rocm-smi JSON parsing (pure function, canned data)
    canned = ('{"card0": {"Card Series": "AMD Radeon RX 9070 XT", '
              '"sclk (MHz)": "3285", "mclk (MHz)": "2505", '
              '"Average Socket Power (W)": "304", "GPU use (%)": "100", '
              '"Temperature (Sensor edge) (C)": "71"}}')
    parsed = psh.parse_rocm_smi_json(canned)
    check("rocm-smi parse: name", parsed["card0"]["name"]
          == "AMD Radeon RX 9070 XT")
    check("rocm-smi parse: clocks", parsed["card0"]["core_mhz"] == 3285.0
          and parsed["card0"]["mem_mhz"] == 2505.0)
    check("rocm-smi parse: power/activity/temp",
          parsed["card0"]["power_w"] == 304.0
          and parsed["card0"]["activity_pct"] == 100.0
          and parsed["card0"]["temp_c"] == 71.0)

    # Timer resolution is a positive, sane number
    res = psh.timer_resolution_s(spins=20000)
    check("timer resolution positive and < 1 ms", 0 < res < 1e-3)

    # Stored Dec 26 grades file exists and says HOLDS x3
    import json as _json
    grades = _json.load(open(os.path.join(
        os.path.dirname(__file__), "..", "power_state_hold_grades.json")))
    check("stored grades: 3 devices, all HOLDS",
          len(grades["devices"]) == 3
          and all(dv["verdict"] == "HOLDS" for dv in grades["devices"]))

    # Spec table sanity
    check("9070 XT spec present", psh.spec_for("AMD Radeon RX 9070 XT")
          ["mem_max_mhz"] == 2500)
    check("5700 XT spec present", psh.spec_for("AMD Radeon RX 5700 XT")
          ["mem_max_mhz"] == 1750)
    check("unknown card has no spec", psh.spec_for("GeForce RTX 4090")
          is None)


if __name__ == "__main__":
    test_power_state_hold_end_to_end()
    print(f"power_state_hold: {PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
