import json, os, collections
P = os.path.expanduser("~/fp8-hammer/results/f1.jsonl")
rows = [json.loads(ln) for ln in open(P)]
print(f"F1 rows: {len(rows)}", flush=True)
errs = [r for r in rows if "error" in r]
print(f"error cells: {len(errs)}", flush=True)
for r in errs[:10]: print("  ERR", r.get("fmt"), r.get("layout"), r.get("M"), r.get("N"), r.get("K"), r["error"], flush=True)
ok = [r for r in rows if "error" not in r]
nz = [r for r in ok if (r.get("pick_rel_l2") or 0) > 0 or (r.get("best_rel_l2") or 0) > 0]
print(f"cells with ANY nonzero rel_l2 (dyadic inputs; nonzero = signal): {len(nz)}", flush=True)
for r in nz[:20]:
    print(f"  NZ {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']} pick_rel={r.get('pick_rel_l2')} best_rel={r.get('best_rel_l2')} pick_max={r.get('pick_max_abs_err')} best_max={r.get('best_max_abs_err')}", flush=True)
ok.sort(key=lambda r: -r.get("ratio", 0))
print("TOP 15 worst pick ratios:", flush=True)
for r in ok[:15]:
    print(f"  {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']} ratio={r['ratio']:.3f} pick_idx={r['pick_index']} ({r['pick_ms']:.4f} ms) best_idx={r['best_index']} rank={r['best_rank']} ({r['best_ms']:.4f} ms) ncand={r['n_candidates']}", flush=True)
agg = collections.defaultdict(list)
for r in ok: agg[(r["fmt"], r["layout"])].append(r["ratio"])
print("ratio stats by fmt x layout (max / mean / n>1.5 / n>2 / n>5):", flush=True)
for k in sorted(agg):
    v = agg[k]
    print(f"  {k}: {max(v):.3f} / {sum(v)/len(v):.3f} / {sum(1 for x in v if x>1.5)} / {sum(1 for x in v if x>2)} / {sum(1 for x in v if x>5)}  (n={len(v)})", flush=True)
aggf = collections.defaultdict(list)
for r in ok: aggf[r["fmt"]].append(r["ratio"])
for k in sorted(aggf):
    v = aggf[k]
    print(f"  fmt {k}: max {max(v):.3f} mean {sum(v)/len(v):.3f} n>2: {sum(1 for x in v if x>2)}", flush=True)
br = collections.Counter(r["best_rank"] for r in ok)
print("best_rank histogram:", dict(sorted(br.items())), flush=True)
nc = collections.Counter(r["n_candidates"] for r in ok)
print("n_candidates histogram:", dict(sorted(nc.items())), flush=True)
print("ANALYZE F1 DONE", flush=True)
