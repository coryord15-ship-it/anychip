import json, os, collections
P = os.path.expanduser("~/fp8-hammer/results/f4.jsonl")
rows = [json.loads(ln) for ln in open(P)]
cells = [r for r in rows if r.get("mode") == "f4"]
print(f"F4 cells: {len(cells)}", flush=True)
errs = [r for r in cells if "error" in r]
print(f"error cells: {len(errs)}", flush=True)
for r in errs[:8]: print("  ERR", r.get("scale_mode"), r.get("dist"), r.get("fmt"), r.get("M"), r.get("N"), r.get("K"), str(r["error"])[:130], flush=True)
ok = [r for r in cells if "error" not in r]
def tf(r): return 2.0*r["M"]*r["N"]*r["K"]/(r["ms"]*1e-3)/1e12 if r.get("ms", 0) > 0 else None
print("--- e4m3 2048x2048x4096 ---", flush=True)
for r in ok:
    if r["fmt"] == "e4m3" and (r["M"], r["N"], r["K"]) == (2048, 2048, 4096):
        print(f"  {r['scale_mode']:9s} {r['dist']:8s} aquant={r['a_quant_rel_l2']:.4g} gemm_rel={r['gemm_rel_l2']:.4g} TF={tf(r)}", flush=True)
print("--- gemm_rel stats per scale_mode x dist (both fmts, all shapes) ---", flush=True)
agg = collections.defaultdict(list)
for r in ok: agg[(r["scale_mode"], r["dist"])].append(r["gemm_rel_l2"])
for k in sorted(agg):
    v = agg[k]; print(f"  {k[0]:9s} {k[1]:8s} max={max(v):.4g} mean={sum(v)/len(v):.4g} n={len(v)}", flush=True)
print("--- native per-tensor TF (e4m3, gauss) ---", flush=True)
for r in ok:
    if r["scale_mode"] == "tensor" and r["fmt"] == "e4m3" and r["dist"] == "gauss":
        print(f"  {r['M']}x{r['N']}x{r['K']}: TF={tf(r)} gemm_rel={r['gemm_rel_l2']:.4g}", flush=True)
print("ANALYZE F4 DONE", flush=True)
