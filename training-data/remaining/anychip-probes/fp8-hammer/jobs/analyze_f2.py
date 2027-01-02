import json, os, collections
P = os.path.expanduser("~/fp8-hammer/results/f2.jsonl")
rows = [json.loads(ln) for ln in open(P)]
print(f"F2 rows: {len(rows)}", flush=True)
errs = [r for r in rows if "error" in r]
print(f"init-error cells: {len(errs)}", flush=True)
for r in errs[:12]: print("  ERR", r.get("fmt"), r.get("layout"), r.get("M"), r.get("N"), r.get("K"), r["error"], flush=True)
noheur = [r for r in rows if "error" not in r and (r.get("heuristic_rc") not in (0,) or r.get("n_candidates", 0) == 0)]
print(f"cells with heuristic failure / zero candidates: {len(noheur)}", flush=True)
for r in noheur[:30]:
    print(f"  NOHEUR {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']} rc={r.get('heuristic_rc')} n={r.get('n_candidates')}", flush=True)
runfail = [r for r in rows if "error" not in r and r.get("n_candidates", 0) > 0 and r.get("first_run_status") not in (0, -999)]
print(f"cells where first candidate failed to run: {len(runfail)}", flush=True)
for r in runfail[:15]:
    print(f"  RUNFAIL {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']} status={r.get('first_run_status')} idx={r.get('first_index')}", flush=True)
# candidate-count map by orientation x format
agg = collections.defaultdict(list)
for r in rows:
    if "error" not in r: agg[(r["fmt"], r["layout"])].append(r.get("n_candidates", 0))
print("n_candidates by fmt x layout (min/mean/max, cells with <16):", flush=True)
for k in sorted(agg):
    v = agg[k]
    print(f"  {k}: {min(v)} / {sum(v)/len(v):.1f} / {max(v)}, <16: {sum(1 for x in v if x < 16)} of {len(v)}", flush=True)
# NN focus: which NN cells are thin?
nn = [r for r in rows if r.get("layout") == "NN" and "error" not in r]
thin = [r for r in nn if r.get("n_candidates", 0) < 16]
print(f"NN cells with <16 candidates: {len(thin)}/{len(nn)}", flush=True)
for r in thin[:25]:
    print(f"  NN-THIN {r['fmt']} {r['M']}x{r['N']}x{r['K']} n={r['n_candidates']} first_idx={r['first_index']} ws={r['first_workspace']}", flush=True)
# workspace demand
ws = [r for r in rows if "error" not in r and r.get("first_workspace", 0) > 0]
print(f"cells whose first pick demands workspace > 0: {len(ws)}", flush=True)
for r in ws[:10]:
    print(f"  WS {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']} ws={r['first_workspace']}", flush=True)
print("ANALYZE F2 DONE", flush=True)
