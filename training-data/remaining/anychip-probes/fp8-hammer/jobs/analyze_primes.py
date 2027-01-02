import json, os, collections
P = os.path.expanduser("~/fp8-hammer/results/f8_primes.jsonl")
rows = [json.loads(ln) for ln in open(P)]
print(f"primes rows: {len(rows)}", flush=True)
errs = [r for r in rows if "error" in r]
print(f"error cells: {len(errs)}", flush=True)
for r in errs[:10]: print("  ERR", r.get("fmt"), r.get("layout"), r.get("M"), r.get("N"), r.get("K"), r["error"], flush=True)
ok = [r for r in rows if "error" not in r]
nz = [r for r in ok if (r.get("pick_rel_l2") or 0) > 0 or (r.get("best_rel_l2") or 0) > 0]
print(f"nonzero-error cells: {len(nz)}", flush=True)
ok.sort(key=lambda r: -r["ratio"])
print("TOP 10 worst prime-shape ratios:", flush=True)
for r in ok[:10]:
    print(f"  {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']} ratio={r['ratio']:.3f} pick={r['pick_ms']:.4f} best={r['best_ms']:.4f} ncand={r['n_candidates']}", flush=True)
agg = collections.defaultdict(list)
for r in ok: agg[r["layout"]].append(r["ratio"])
for k in sorted(agg):
    v = agg[k]; print(f"  {k}: max {max(v):.3f} mean {sum(v)/len(v):.3f} n>2 {sum(1 for x in v if x>2)}", flush=True)
allv = [r["ratio"] for r in ok]
print(f"overall: max {max(allv):.3f} mean {sum(allv)/len(allv):.3f} n>2 {sum(1 for x in allv if x>2)} n>1.5 {sum(1 for x in allv if x>1.5)}", flush=True)
print("ANALYZE PRIMES DONE", flush=True)
