import json, os
P = os.path.expanduser("~/fp8-hammer/results/f8_coldwarm.jsonl")
rows = [json.loads(ln) for ln in open(P)]
print(f"coldwarm cells: {len(rows)}", flush=True)
dr = [r for r in rows if r.get("drift")]
print(f"drifts: {len(dr)}/{len(rows)}", flush=True)
for r in dr: print("  DRIFT", r, flush=True)
errs = [r for r in rows if r.get("pick_cold", -1) < 0 or r.get("pick_warm", -1) < 0]
print(f"cells with a failed pick call: {len(errs)}", flush=True)
for r in errs[:6]: print("  ", r, flush=True)
print("ANALYZE COLDWARM DONE", flush=True)
