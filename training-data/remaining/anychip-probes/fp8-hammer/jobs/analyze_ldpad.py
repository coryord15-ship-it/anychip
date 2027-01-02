import json, os, collections
P = os.path.expanduser("~/fp8-hammer/results/f8_ldpad.jsonl")
rows = [json.loads(ln) for ln in open(P)]
pad = [r for r in rows if r.get("mode") == "ldpad"]
base = [r for r in rows if r.get("mode") == "ldpad_base"]
print(f"ldpad cells: {len(pad)}, base records: {len(base)}", flush=True)
def key(r): return (r["fmt"], r["layout"], r["M"], r["N"], r["K"])
bm = {key(r): r for r in base if "ratio" in r}
errs = [r for r in pad if "error" in r]
print(f"pad error cells: {len(errs)}", flush=True)
for r in errs[:8]: print("  ERR", r.get("fmt"), r.get("layout"), r.get("M"), r.get("N"), r.get("K"), r.get("ldpad"), r["error"], flush=True)
rows2 = []
for r in pad:
    if "error" in r or "ratio" not in r: continue
    b = bm.get(key(r))
    side = "lda" if r["ldpad"]["padA"] else "ldb"
    rows2.append((side, r, b))
print(f"comparable cells: {len(rows2)}", flush=True)
# effect: padded pick_ms vs base pick_ms; padded ratio vs base ratio; pick changes
chg = [x for x in rows2 if x[1].get("pick_index") != (x[2].get("pick_index") if x[2] else None)]
print(f"cells where +1 padding changed the pick: {len(chg)}/{len(rows2)}", flush=True)
slow = []
for side, r, b in rows2:
    if b and b.get("pick_ms", 0) > 0:
        slow.append((r["pick_ms"]/b["pick_ms"], side, r, b))
slow.sort(reverse=True)
print("TOP pick-time slowdowns from +1 padding (padded/base):", flush=True)
for s, side, r, b in slow[:10]:
    print(f"  {s:.3f}x {side} {r['fmt']} {r['layout']} {r['M']}x{r['N']}x{r['K']} pick {b['pick_ms']:.4f}->{r['pick_ms']:.4f} ms, ratio {b['ratio']:.2f}->{r['ratio']:.2f}, pickidx {b['pick_index']}->{r['pick_index']}", flush=True)
import statistics
sp = [s for s,_,_,_ in slow]
print(f"pick-time factor: median {statistics.median(sp):.3f}, max {max(sp):.3f}, cells >1.25x: {sum(1 for s in sp if s>1.25)}, >2x: {sum(1 for s in sp if s>2)}", flush=True)
nz = [r for r in pad if (r.get("pick_rel_l2") or 0) > 0 or (r.get("best_rel_l2") or 0) > 0]
print(f"nonzero-error pad cells: {len(nz)}", flush=True)
print("ANALYZE LDPAD DONE", flush=True)
