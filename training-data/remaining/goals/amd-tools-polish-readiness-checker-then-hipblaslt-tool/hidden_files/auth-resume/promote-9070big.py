#!/usr/bin/env python3
"""Promote blk-9070-big verdicts into candidates.json (gfx1201, beds.big).
Preserves the existing beds.small entries; the row verdict stays
AUTHENTICATED only if every measured bed authenticates (all do for the
five 8-bit-class rows; the three FAILED rows were already FAILED)."""
import json

CAND = "~/workspace/amd-tools/profiles/candidates.json"
BASE_PPL = 14.308291049579243
ROWS = {
 "f16_e4m11":           (14.310509528389401, 1.0000, "AUTHENTICATED"),
 "blk_int8el_b16_fp16": (14.312179596416918, 0.7682, "AUTHENTICATED"),
 "B8-X2":               (14.314426034144894, 0.8047, "AUTHENTICATED"),
 "B8-X1":               (14.333019683594626, 0.7708, "AUTHENTICATED"),
 "blk_f8_e4m3_b32_fp16": (14.34515285942198, 0.6458, "AUTHENTICATED"),
 "blk_int4el_b16_fp16": (14.955435025232903, 0.3594, "FAILED"),
 "B4-X1":               (15.394916166165517, 0.4193, "FAILED"),
 "F4-X1":               (1820029.6968101643, 0.0312, "FAILED"),
}
d = json.load(open(CAND))
seen = set()
for e in d["gfx1201"]:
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
        "carrier": "fp16",
        "vram_peak_bytes": 9222525952,
    }
    seen.add(name)
assert seen == set(ROWS), f"missing: {set(ROWS) - seen}"
json.dump(d, open(CAND, "w"), indent=1)
print("candidates.json: gfx1201 beds.big written for", len(seen))
