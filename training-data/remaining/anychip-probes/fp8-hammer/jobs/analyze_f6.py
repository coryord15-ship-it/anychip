import json, os
P = os.path.expanduser("~/fp8-hammer/results/f6.jsonl")
rows = [json.loads(ln) for ln in open(P)]
cells = [r for r in rows if r.get("mode") == "f6"]
print(f"F6 cells: {len(cells)}", flush=True)
print("sample keys:", sorted(cells[0].keys()) if cells else None, flush=True)
errs = [r for r in cells if "error" in r]
print(f"error/refusal cells: {len(errs)}", flush=True)
for r in errs[:10]: print("  ERR", r.get("fmt_a"), r.get("fmt_b"), r.get("dist"), r.get("M"), r.get("N"), r.get("K"), str(r["error"])[:150], flush=True)
ok = [r for r in cells if "error" not in r]
import collections
agg = collections.defaultdict(list)
for r in ok: agg[(r["fmt_a"], r["fmt_b"], r["dist"])].append(r["gemm_rel_l2"])
for k in sorted(agg):
    v = agg[k]; print(f"  A={k[0]} B={k[1]} {k[2]:8s}: gemm_rel max={max(v):.4g} mean={sum(v)/len(v):.4g} n={len(v)}", flush=True)
print("ANALYZE F6 DONE", flush=True)
