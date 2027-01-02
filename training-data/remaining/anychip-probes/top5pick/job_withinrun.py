import json, os
rows=[json.loads(l) for l in open(os.path.expanduser("~/wave4-results-g1/results.jsonl"))]
p46=[r for r in rows if r.get('phase')=='p46']
for W in (5,8):
    npass=0; misses=[]
    for r in p46:
        cands=[c for c in r['candidates'] if c['ms']>0]
        best=min(c['ms'] for c in cands)
        wbest=min(c['ms'] for c in cands[:W])
        ok = wbest <= 1.05*best
        npass+=ok
        if not ok: misses.append(f"{r['dtype']} {r['layout']} {r['M']}x{r['N']}x{r['K']} w{W}best={wbest:.6f} true={best:.6f} ratio={wbest/best:.3f}")
    print(f"WITHIN-G1 W={W}: {npass}/47", flush=True)
    for m in misses: print("  MISS", m, flush=True)
print("WITHINRUN_DONE", flush=True)
