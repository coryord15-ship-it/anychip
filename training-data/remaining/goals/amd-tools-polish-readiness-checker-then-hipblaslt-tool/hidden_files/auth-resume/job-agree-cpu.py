#!/usr/bin/env python3
"""Agreements + verdicts for blk-cpu-small (mean of per-prompt token-id
match ratios over min length vs the block's own baseline — the Drop 6
method)."""
import json, os

os.nice(10)
RES = "/mnt/nvme-stage/auth-work/results"
ORDER = ["f16_e4m11", "blk_int8el_b16_fp16", "B8-X2", "B8-X1",
         "blk_f8_e4m3_b32_fp16", "blk_int4el_b16_fp16", "B4-X1", "F4-X1"]

def agreement(base_gens, cand_gens):
    per = []
    for b, c in zip(base_gens, cand_gens):
        bi, ci = b["ids"], c["ids"]
        n = min(len(bi), len(ci))
        per.append(sum(1 for i in range(n) if bi[i] == ci[i]) / n if n else 0.0)
    return sum(per) / len(per)

block = "blk-cpu-small"
base = json.load(open(f"{RES}/{block}__baseline.json"))
print(f"baseline ppl={base['ppl']:.10f}")
for cand in ORDER:
    r = json.load(open(f"{RES}/{block}__{cand}.json"))
    ag = agreement(base["generations"], r["generations"])
    d = (r["ppl"] - base["ppl"]) / base["ppl"] * 100
    verdict = "AUTHENTICATED" if (d <= 5.0 and ag >= 0.50) else "FAILED"
    print(f"{cand}: ppl={r['ppl']:.10f} delta_pct={d:+.3f} "
          f"agreement={ag:.4f} verdict={verdict} carrier={r['carrier']}")
for who in ("baseline", "B4-X1", "F4-X1"):
    r = json.load(open(f"{RES}/{block}__{who}.json"))
    g = [x for x in r["generations"] if "haiku" in x["prompt"]][0]
    print(f"SAMPLE {who} haiku: {g['text']!r}")
print("=== done ===")
