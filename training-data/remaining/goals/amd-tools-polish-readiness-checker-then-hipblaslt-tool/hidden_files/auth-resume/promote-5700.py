#!/usr/bin/env python3
"""Promote blk-5700-small verdicts into candidates.json (gfx1010) and
apply the F-grade rule in house_types.json. Values: runner result
JSONs on staging (ppl, full precision) + agreement computed as mean of
per-prompt token-id match ratios over min length (the method that
reproduces Drop 4's published blk-9070-small agreements)."""
import json

CAND = "~/workspace/amd-tools/profiles/candidates.json"
HOUSE = "~/workspace/amd-tools/house_types.json"
BASE_PPL = 16.918564546109575
PEAK = 7406483456
ROWS = {
 "f16_e4m11":           (16.91721622308894, 1.0000, "AUTHENTICATED"),
 "blk_int8el_b16_fp16": (16.890604185184973, 0.9557, "AUTHENTICATED"),
 "B8-X2":               (16.978321735451924, 0.8828, "AUTHENTICATED"),
 "B8-X1":               (16.83945803477731, 0.8342, "AUTHENTICATED"),
 "blk_f8_e4m3_b32_fp16": (16.744829505193348, 0.7462, "AUTHENTICATED"),
 "blk_int4el_b16_fp16": (17.810043926374785, 0.1155, "FAILED"),
 "B4-X1":               (18.211640900960276, 0.2149, "FAILED"),
 "F4-X1":               (9664570.28259198, 0.0000, "FAILED"),
}

d = json.load(open(CAND))
seen = set()
for e in d["gfx1010"]:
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
            "carrier": "fp16",
            "vram_peak_bytes": PEAK,
        }},
        "verdict": verdict,
    }
    seen.add(name)
assert seen == set(ROWS), f"missing: {set(ROWS) - seen}"
json.dump(d, open(CAND, "w"), indent=1)
print("candidates.json: gfx1010 live_test written for", len(seen))

h = json.load(open(HOUSE))
earned = {"B8-X1": "B8-F1", "B8-X2": "B8-F2"}
for c in h["candidates"]:
    if c["code"] in earned:
        c["final_code"] = earned[c["code"]]
        c["real_world_tested"] = True
        print(f"house_types: {c['code']} -> final_code {c['final_code']}, "
              f"real_world_tested True")
json.dump(h, open(HOUSE, "w"), indent=1)
print("done")
