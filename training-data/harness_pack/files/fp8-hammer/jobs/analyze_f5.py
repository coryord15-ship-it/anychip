import json, os, collections
P = os.path.expanduser("~/fp8-hammer/results/f5.jsonl")
rows = [json.loads(ln) for ln in open(P)]
prim = [r for r in rows if r.get("mode") == "pick"]
print(f"F5 total lines: {len(rows)}, pick records: {len(prim)}", flush=True)
sigs = collections.Counter((r["fmt"], r["layout"], r["M"], r["N"], r["K"]) for r in prim)
print(f"distinct shape sigs: {len(sigs)}; duplicated sigs: {[k for k,v in sigs.items() if v>1][:8]}", flush=True)
errs = [r for r in prim if "error" in r]
print(f"error cells: {len(errs)}", flush=True)
for r in errs[:10]: print("  ERR", r.get("fmt"), r.get("layout"), r.get("M"), r.get("N"), r.get("K"), r["error"], flush=True)
ok = [r for r in prim if "error" not in r and "ratio" in r]
nz = [r for r in ok if (r.get("pick_rel_l2") or 0) > 0 or (r.get("best_rel_l2") or 0) > 0]
print(f"nonzero-error cells: {len(nz)}", flush=True)
for r in nz[:10]:
    print(f"  NZ {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']} pick_rel={r.get('pick_rel_l2')} best_rel={r.get('best_rel_l2')}", flush=True)
ok.sort(key=lambda r: -r["ratio"])
print("TOP 12 worst:", flush=True)
for r in ok[:12]:
    print(f"  {r['fmt']} {r['layout']} M={r['M']} N={r['N']} K={r['K']} ratio={r['ratio']:.3f} pick={r['pick_ms']:.4f}ms best={r['best_ms']:.4f}ms", flush=True)
# decode (M=1) vs prefill summary
for label, sel in (("decode M=1", lambda r: r["M"]==1), ("prefill M>=512", lambda r: r["M"]>=512)):
    v = [r["ratio"] for r in ok if sel(r)]
    if v: print(f"{label}: n={len(v)} max={max(v):.3f} mean={sum(v)/len(v):.3f} n>2={sum(1 for x in v if x>2)}", flush=True)
# per model: Glimmer K in {6656,4096,19968} vs Qwen4 K in {2048,4096,512}
def model(r):
    if r["K"] in (6656,19968) or (r["N"]==6656 and r["K"]==4096) or r["N"]==202048: return "glimmer"
    return "qwen4"
agg = collections.defaultdict(list)
for r in ok: agg[model(r)].append(r["ratio"])
for k, v in agg.items(): print(f"{k}: n={len(v)} max={max(v):.3f} mean={sum(v)/len(v):.3f}", flush=True)
# best TF achieved (best_ms) at prefill shapes
tf = []
for r in ok:
    if r["best_ms"] > 0: tf.append((2.0*r["M"]*r["N"]*r["K"]/(r["best_ms"]*1e-3)/1e12, r))
tf.sort(reverse=True)
print("TOP 5 best-kernel TFLOPS:", flush=True)
for t, r in tf[:5]: print(f"  {t:.1f} TF {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']}", flush=True)
print("ANALYZE F5 DONE", flush=True)
