import os, sys, json, struct
import numpy as np

CONFIG = __CFG__  # fill_submit placeholder (unused)

sys.path.insert(0, r"D:\our-exl3\doors")
import doors_lib as dl

MASTER = r"D:\our-exl3\doors\glimmer\glimmer-master-f16.gguf"
OUT = r"D:\our-exl3\doors\glimmer\sensitivity-map.json"

def q8_rel_l2_chunked(W):
    # W: float32 (rows, cols). Q8_0 roundtrip in row chunks; returns rel L2.
    num = 0.0; den = 0.0
    CH = 512
    for i in range(0, W.shape[0], CH):
        x = np.ascontiguousarray(W[i:i + CH])
        flat = x.reshape(-1, 32)
        amax = np.abs(flat).max(axis=1)
        d = (amax / 127.0).astype(np.float32)
        dsafe = np.where(d > 0, d, 1.0)
        q = np.clip(np.round(flat / dsafe[:, None]), -127, 127)
        dec = (q * dsafe[:, None]).reshape(x.shape)
        num += float(((x - dec) ** 2).sum()); den += float((x ** 2).sum())
    return (num / max(den, 1e-30)) ** 0.5

ver, kvs, tensors, base = dl.gguf_read_full(MASTER)
rows = []
names = list(tensors.keys())
for idx, name in enumerate(names):
    dims, ty, off = tensors[name]
    elig = dl.recipe_eligible(name, dims, ty)
    if not elig:
        continue
    W = dl.read_f16_any(MASTER, base, (dims, ty, off))
    rl = q8_rel_l2_chunked(W)
    rows.append({"name": name, "dims": list(dims), "params": int(np.prod(dims)),
                 "q8_rel_l2": rl, "rms": float(np.sqrt((W ** 2).mean()))})
    del W
    if idx % 50 == 0:
        print(f"SCAN {idx}/{len(names)} done_tensors={len(rows)}", flush=True)

rows.sort(key=lambda r: -r["q8_rel_l2"])
out = {"model": "glimmer-1.5", "signal": "q8_0 roundtrip rel_l2 per eligible matrix (weight-space fragility proxy; perplexity probes validate the top before allocation locks)",
       "orientation_note": "weight-space pass is orientation-free; all GPU-side probe math runs TN per PRE-REGISTERED-glimmer amendment 2",
       "n_eligible": len(rows), "ranking": rows}
with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
print("SCAN_DONE n=", len(rows), flush=True)
for r in rows[:15]:
    print("FRAGILE", r["name"], "rel_l2", round(r["q8_rel_l2"], 5), "params", r["params"], flush=True)
for r in rows:
    if r["name"] == "output.weight":
        print("OUTPUT_WEIGHT rel_l2", round(r["q8_rel_l2"], 5), "rank", rows.index(r) + 1, "of", len(rows), flush=True)
for r in rows[-5:]:
    print("ROBUST", r["name"], "rel_l2", round(r["q8_rel_l2"], 5), flush=True)
print("=== GLIMMER SCAN PASS 1 DONE ===", flush=True)
