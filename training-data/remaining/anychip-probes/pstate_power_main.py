# ==== AnyChip power_state_hold: power top-up leg.
# The main run's per-tick power reads were starved by a global
# failure counter (the 9070 exposes no PMLog power sensor; its three
# failures disabled power sampling for every adapter before the burns
# began). Clock verdicts are unaffected - this leg only fills the
# power column: 20 s GEMV burn per device, power sampled per tick
# with per-adapter availability.
import base64
import json
import struct
import time

import numpy as np

ROWS, K = 4096, 4096
RESULTS = {"job": "anychip-pstate-hold-power", "devices": [],
           "errors": []}


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def main():
    reader = ADLReader()
    by_key = {}
    for ad in reader.adapters():
        k = adl_key(ad["name"])
        if k:
            by_key[k] = ad
    for match in ["9070", "5700", "Graphics"]:
        key = match.lower()
        ad = by_key[key]
        cx = Compute(match)
        pipe, _ = cx.make_pipeline(base64.b64decode(GEMV_SPV_B64), 16)
        rng = np.random.default_rng(99)
        ba = cx.make_buffer(ROWS * K * 4)
        ba.write(rng.standard_normal(ROWS * K).astype(np.float32).tobytes())
        bb = cx.make_buffer(K * 4)
        bb.write(rng.standard_normal(K).astype(np.float32).tobytes())
        bo = cx.make_buffer(256 * 4)
        cx.bind(pipe, [ba, bb, bo])
        t8 = cx.run(pipe, struct.pack("<IIII", 5, ROWS, K, 8), 256)
        reps = max(4, min(int(8 * (1.0 / max(t8, 1e-3))), 4096))
        samples = []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 20:
            cx.run(pipe, struct.pack("<IIII", 5, ROWS, K, reps), 256)
            a = reader.activity(ad["index"])
            got = reader.power_w(ad["index"])
            if a:
                samples.append({
                    "t": time.perf_counter() - t0,
                    "core_mhz": a["core_mhz"], "mem_mhz": a["mem_mhz"],
                    "activity_pct": a["activity_pct"],
                    "power_w": got["power_w"] if got else None})
        sus = summarize(samples, warmup_s=5.0)
        rec = {"device": ad["name"], "samples": samples,
               "sustained_power_w": sus["power_w"],
               "sustained_core_mhz": sus["core_mhz"],
               "sustained_mem_mhz": sus["mem_mhz"],
               "activity_pct": sus["activity_pct"]}
        RESULTS["devices"].append(rec)
        result_line("power", {k: v for k, v in rec.items()
                              if k != "samples"})
        del cx
    print("RESULT " + json.dumps({"kind": "summary", **RESULTS},
                                 separators=(",", ":")), flush=True)
    print("=== ANYCHIP-PSTATE-HOLD-POWER DONE (status=done) ===",
          flush=True)


main()
