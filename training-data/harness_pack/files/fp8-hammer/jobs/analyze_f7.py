import json, os, collections
P = os.path.expanduser("~/fp8-hammer/results/f7.jsonl")
rows = [json.loads(ln) for ln in open(P)]
prim = [r for r in rows if r.get("mode") == "pick"]
print(f"F7 pick records: {len(prim)} (total lines {len(rows)})", flush=True)
errs = [r for r in prim if "error" in r]
print(f"error cells: {len(errs)}", flush=True)
for r in errs[:12]: print("  ERR", r.get("fmt"), r.get("layout"), r.get("M"), r.get("N"), r.get("K"), r.get("fill"), r["error"], flush=True)
ok = [r for r in prim if "error" not in r]
byfill = collections.defaultdict(list)
for r in ok: byfill[r["fill"]].append(r)
for f in ("dyadic", "rand", "wide", "denorm", "floor"):
    v = byfill.get(f, [])
    if not v: continue
    mx = max((r.get("pick_rel_l2") or 0) for r in v)
    mxb = max((r.get("best_rel_l2") or 0) for r in v)
    slow = max(r["ratio"] for r in v)
    print(f"{f}: n={len(v)} max_pick_rel={mx:.4g} max_best_rel={mxb:.4g} max_ratio={slow:.2f}", flush=True)
big = sorted(ok, key=lambda r: -(r.get("pick_rel_l2") or 0))[:12]
print("TOP pick_rel_l2 cells:", flush=True)
for r in big:
    print(f"  {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']} fill={r['fill']} pick_rel={r.get('pick_rel_l2')} best_rel={r.get('best_rel_l2')} ratio={r['ratio']:.2f}", flush=True)
print("ANALYZE F7 DONE", flush=True)
