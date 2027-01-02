import json, os
rows = []
for f in ("f3_coarse.jsonl", "f3_refine.jsonl"):
    rows += [json.loads(ln) for ln in open(os.path.expanduser("~/fp8-hammer/results/" + f))]
def tf(r): return 2.0*r["M"]*r["N"]*r["K"]/(r["best_ms"]*1e-3)/1e12 if r.get("best_ms",0)>0 else -1
data = {}
for r in rows:
    if "error" in r or "ratio" not in r: continue
    data[(r["fmt"], r["M"], r["N"], r["K"])] = tf(r)
for (M,N,Ks) in [(128,128,[256,512,1024,1536,2048,2560,3072,3584,4096,8192]),
                 (256,256,[256,512,1024,2048,4096,8192]),
                 (512,512,[2048,3072,3584,4096,4608,5120,6144,8192])]:
    for fmt in ("e4m3","e5m2"):
        out = []
        for K in Ks:
            f8 = data.get((fmt,M,N,K), -1); bf = data.get(("bf16",M,N,K), -1)
            if f8>0 and bf>0: out.append(f"K={K}:{f8/bf:.3f}")
        print(f"{fmt} {M}x{N}: " + " ".join(out), flush=True)
print("ANALYZE F3R DONE", flush=True)
