#!/usr/bin/env python3
"""Check pooled-token agreement (total matches / total tokens) against
Drop 4's published blk-9070-small values, then report both methods for
blk-5700-small."""
import json, os

os.nice(10)
RES = "/mnt/nvme-stage/auth-work/results"
ORDER = ["f16_e4m11", "blk_int8el_b16_fp16", "B8-X2", "B8-X1",
         "blk_f8_e4m3_b32_fp16", "blk_int4el_b16_fp16", "B4-X1", "F4-X1"]

def pooled(base_gens, cand_gens):
    m = t = 0
    for b, c in zip(base_gens, cand_gens):
        bi, ci = b["ids"], c["ids"]
        n = min(len(bi), len(ci))
        m += sum(1 for i in range(n) if bi[i] == ci[i])
        t += n
    return m / t if t else 0.0

def mean_ratio(base_gens, cand_gens):
    per = []
    for b, c in zip(base_gens, cand_gens):
        bi, ci = b["ids"], c["ids"]
        n = min(len(bi), len(ci))
        per.append(sum(1 for i in range(n) if bi[i] == ci[i]) / n if n else 0.0)
    return sum(per) / len(per)

for block in ("blk-9070-small", "blk-5700-small"):
    base = json.load(open(f"{RES}/{block}__baseline.json"))
    print(f"=== {block} ===")
    for cand in ORDER:
        r = json.load(open(f"{RES}/{block}__{cand}.json"))
        print(f"{cand}: pooled={pooled(base['generations'], r['generations']):.4f} "
              f"mean_ratio={mean_ratio(base['generations'], r['generations']):.4f} "
              f"lens_base={[len(g['ids']) for g in base['generations']]} "
              f"lens_cand={[len(g['ids']) for g in r['generations']]}")
print("=== done ===")
