import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json, os
sys.path.insert(0, r"D:\our-exl3\step1b")
sys.path.insert(0, r"D:\our-exl3\doors")
import doors_lib as dl

MASTER = r"D:\models\work\auth-phase2\qwen4-f16.gguf"
version, kvs, tensors, mbase = dl.gguf_read_full(MASTER)
names = list(tensors.keys())
tot = 0; elig = 0; elig_names = []
rows = []
for i, nm in enumerate(names):
    dims, ty, off = tensors[nm]
    n = 1
    for d in dims: n *= d
    tot += n
    e = dl.recipe_eligible(nm, dims, ty)
    if e:
        elig += n; elig_names.append((i, nm, n))
    rows.append((n, nm, e))
rows.sort(reverse=True)
print("RESULT " + json.dumps({"kind": "totals", "tensors": len(names), "total_params": tot,
                              "eligible_params": elig, "eligible_tensors": len(elig_names),
                              "master_gib": round(os.path.getsize(MASTER) / 2**30, 2)}), flush=True)
print("RESULT " + json.dumps({"kind": "largest", "top": [(nm, n, e) for n, nm, e in rows[:8]]}), flush=True)
for NSH in (12, 16, 20, 24):
    per = [0] * NSH
    for i, nm, n in elig_names:
        per[i % NSH] += n
    print("RESULT " + json.dumps({"kind": "shard_est", "nsh": NSH,
                                  "max_params": max(per), "min_params": min(per),
                                  "max_hours_at_3.35us": round(max(per) * 3.35e-6 / 3600, 2)}), flush=True)
print("=== DOORS INVENTORY DONE (status=done) ===", flush=True)
