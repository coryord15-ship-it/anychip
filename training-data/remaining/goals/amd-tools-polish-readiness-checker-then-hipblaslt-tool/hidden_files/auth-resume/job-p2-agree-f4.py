import json, os
os.nice(10)
RES="/mnt/nvme-stage/auth-work/phase2/results"
def agree(a,b):
    wa,wb=a.split(),b.split(); n=min(len(wa),len(wb))
    return sum(1 for i in range(n) if wa[i]==wb[i])/n if n else 0.0
base=json.load(open(f"{RES}/C2__baseline.json")); cand=json.load(open(f"{RES}/C2__F4-X1.json"))
scores=[agree(g1,g2) for g1,g2 in zip(base["generations"],cand["generations"])]
print(f"C2: ppl base={base['ppl']:.4f} cand={cand['ppl']:.4f} delta={(cand['ppl']-base['ppl'])/base['ppl']*100:+.2f}% agreement={sum(scores)/len(scores):.3f} per-prompt={[round(s,2) for s in scores]}")
print("gen sample:", cand["generations"][0][:120])
print("=== done ===")
