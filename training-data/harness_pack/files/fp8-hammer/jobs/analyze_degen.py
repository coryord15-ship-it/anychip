import json, os, collections
P = os.path.expanduser("~/fp8-hammer/results/f8_degen.jsonl")
rows = [json.loads(ln) for ln in open(P)]
print(f"degen cases: {len(rows)}", flush=True)
agg = collections.Counter()
for r in rows:
    agg[(r["case"], r["verdict"])] += 1
    print(f"  {r['fmt']} {r['layout']} {r['case']}: {r['verdict']} (detail: {str(r.get('detail'))[:110]})", flush=True)
print(dict(agg), flush=True)
print("ANALYZE DEGEN DONE", flush=True)
