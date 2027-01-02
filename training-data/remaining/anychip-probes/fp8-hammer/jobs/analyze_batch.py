import json, os
P = os.path.expanduser("~/fp8-hammer/results/f8_batch.jsonl")
rows = [json.loads(ln) for ln in open(P)]
print(f"batch rows: {len(rows)}", flush=True)
for r in rows:
    if "error" in r:
        print(f"  ERR {r['fmt']} {r['M']}x{r['N']}x{r['K']} B={r['B']} {r['error']}", flush=True)
    else:
        print(f"  {r['fmt']} {r['M']}x{r['N']}x{r['K']} B={r['B']} stride={r['stride']} pick={r['pick_index']} ncand={r['n_candidates']} per_gemm_us={r['per_gemm_us']} rel={r['rel_l2']}", flush=True)
print("ANALYZE BATCH DONE", flush=True)
