#!/usr/bin/env python3
"""Promote blk-cpu-big verdicts into candidates.json (9900X3D, beds.big).
Preserves beds.small; carrier fp32; vram_peak_bytes null (RAM-resident).
Numbers from job 20261213-002201-auth-cpu-big + agreement job
20261213-010350-auth-agree-cpu-big."""
import json

CAND = "~/workspace/amd-tools/profiles/candidates.json"
BASE_PPL = 14.311258214417661
ROWS = {
 "f16_e4m11":           (14.311199668493519, 1.0000, "AUTHENTICATED"),
 "blk_int8el_b16_fp16": (14.312314646258228, 0.8568, "AUTHENTICATED"),
 "B8-X2":               (14.315308720786017, 0.7109, "AUTHENTICATED"),
 "B8-X1":               (14.334402168292089, 0.7708, "AUTHENTICATED"),
 "blk_f8_e4m3_b32_fp16": (14.345795407065125, 0.6913, "AUTHENTICATED"),
 "blk_int4el_b16_fp16": (14.954382922305188, 0.3594, "FAILED"),
 "B4-X1":               (15.398227296791704, 0.4193, "FAILED"),
 "F4-X1":               (1803795.3132851496, 0.0312, "FAILED"),
}
d = json.load(open(CAND))
seen = set()
for e in d["9900X3D"]:
    name = e["name"]
    if name not in ROWS:
        continue
    ppl, agr, verdict = ROWS[name]
    lt = e.setdefault("live_test", {"phase": "per-device", "beds": {}})
    lt.setdefault("beds", {})["big"] = {
        "verdict": verdict,
        "ppl": ppl,
        "ppl_baseline": BASE_PPL,
        "ppl_delta_pct": round((ppl - BASE_PPL) / BASE_PPL * 100, 3),
        "agreement": agr,
        "carrier": "fp32",
        "vram_peak_bytes": None,
    }
    seen.add(name)
assert seen == set(ROWS), f"missing: {set(ROWS) - seen}"
json.dump(d, open(CAND, "w"), indent=1)
print("candidates.json: 9900X3D beds.big written for", len(seen))
