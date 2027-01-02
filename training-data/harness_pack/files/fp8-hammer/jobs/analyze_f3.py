import json, os, collections
P = os.path.expanduser("~/fp8-hammer/results/f3_coarse.jsonl")
rows = [json.loads(ln) for ln in open(P)]
print(f"F3 coarse rows: {len(rows)}", flush=True)
def tf(r): return 2.0*r["M"]*r["N"]*r["K"]/(r["best_ms"]*1e-3)/1e12 if r.get("best_ms",0)>0 else -1
data = {}
for r in rows:
    if "error" in r: print("ERR", r); continue
    data[(r["fmt"], r["M"], r["N"], r["K"])] = (tf(r), r["ratio"])
for (M,N) in [(128,128)]:
    for fmt in ("e4m3","e5m2"):
        print(f"--- {fmt} {M}x{N}: K, fp8_TF(best), bf16_TF(best), fp8/bf16 ---", flush=True)
        for K in [256,512,1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576]:
            f8 = data.get((fmt,M,N,K), (-1,0))[0]
            bf = data.get(("bf16",M,N,K), (-1,0))[0]
            if f8>0 and bf>0:
                print(f"  K={K}: {f8:.2f} vs {bf:.2f} -> {f8/bf:.3f}", flush=True)
print("ANALYZE F3 DONE", flush=True)
