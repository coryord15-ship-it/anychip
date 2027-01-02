#!/usr/bin/env python3
"""Phase-2 agreement: word-level match between each config's
candidate generations and that config's own baseline generations
(mean of per-prompt token match ratios over min length — the Drop 6
statistic at word level, as labeled in Drop 11's method note)."""
import glob, json, os
os.nice(10)
RES = "/mnt/nvme-stage/auth-work/phase2/results"

def agree(a, b):
    wa, wb = a.split(), b.split()
    n = min(len(wa), len(wb))
    if n == 0:
        return 0.0
    return sum(1 for i in range(n) if wa[i] == wb[i]) / n

for cpath in sorted(glob.glob(f"{RES}/*__blk_f8_e4m3_b32.json")):
    cfg = os.path.basename(cpath).split("__")[0]
    if cfg == "AUTO":
        continue
    base = json.load(open(f"{RES}/{cfg}__baseline.json"))
    cand = json.load(open(cpath))
    scores = [agree(g1, g2) for g1, g2 in
              zip(base["generations"], cand["generations"])]
    print(f"{cfg}: ppl base={base['ppl']:.4f} cand={cand['ppl']:.4f} "
          f"delta={(cand['ppl']-base['ppl'])/base['ppl']*100:+.2f}% "
          f"agreement={sum(scores)/len(scores):.3f} "
          f"per-prompt={[round(s, 2) for s in scores]}")
print("=== done ===")
