#!/usr/bin/env python3
"""Promote blk-cpu-small verdicts into candidates.json (9900X3D).
Carrier fp32; vram_peak_bytes is null (CPU runs are RAM-resident)."""
import json

CAND = "~/workspace/amd-tools/profiles/candidates.json"
BASE_PPL = 16.920519274852463
ROWS = {
 "f16_e4m11":           (16.92105131947157, 1.0000, "AUTHENTICATED"),
 "blk_int8el_b16_fp16": (16.884991543057335, 1.0000, "AUTHENTICATED"),
 "B8-X2":               (16.976341065987413, 0.8073, "AUTHENTICATED"),
 "B8-X1":               (16.84070612261216, 0.8342, "AUTHENTICATED"),
 "blk_f8_e4m3_b32_fp16": (16.742174655183966, 0.7509, "AUTHENTICATED"),
 "blk_int4el_b16_fp16": (17.814752213766464, 0.1103, "FAILED"),
 "B4-X1":               (18.202038637674203, 0.2201, "FAILED"),
 "F4-X1":               (9619904.227461198, 0.0000, "FAILED"),
}

d = json.load(open(CAND))
seen = set()
for e in d["9900X3D"]:
    name = e["name"]
    if name not in ROWS:
        continue
    ppl, agr, verdict = ROWS[name]
    e["live_test"] = {
        "phase": "per-device",
        "beds": {"small": {
            "verdict": verdict,
            "ppl": ppl,
            "ppl_baseline": BASE_PPL,
            "ppl_delta_pct": round((ppl - BASE_PPL) / BASE_PPL * 100, 3),
            "agreement": agr,
            "carrier": "fp32",
            "vram_peak_bytes": None,
        }},
        "verdict": verdict,
    }
    seen.add(name)
assert seen == set(ROWS), f"missing: {set(ROWS) - seen}"
json.dump(d, open(CAND, "w"), indent=1)
print("candidates.json: 9900X3D live_test written for", len(seen))
