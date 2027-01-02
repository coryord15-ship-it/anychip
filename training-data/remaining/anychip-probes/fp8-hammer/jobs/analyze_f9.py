import json, os, collections
P = os.path.expanduser("~/fp8-hammer/results/f9.jsonl")
rows = [json.loads(ln) for ln in open(P)]
print(f"F9 rows: {len(rows)}", flush=True)
errs = [r for r in rows if "error" in r]
print(f"error cells: {len(errs)}", flush=True)
for r in errs[:8]: print("  ERR", r.get("fmt"), r.get("M"), r.get("N"), r.get("K"), r.get("chunks"), r.get("accum"), r["error"], flush=True)
ok = [r for r in rows if "error" not in r]
by = {}
for r in ok: by[(r["fmt"], r["M"], r["N"], r["K"], r["chunks"], r["accum"])] = r
print("rel_l2: native(chunks=1,fp32) vs split fp32 vs split fp16; time ratio vs native", flush=True)
for (M,N,K) in [(512,512,4096),(128,128,16384),(256,256,65536),(1024,1024,8192),(2048,2048,4096),(64,64,262144),(4096,4096,4096),(128,512,131072)]:
    for fmt in ("e4m3","e5m2"):
        nat = by.get((fmt,M,N,K,1,"fp32"))
        if not nat: continue
        parts = [f"{fmt} {M}x{N}x{K} native rel={nat['rel_l2']:.3g} t={nat['total_ms']:.3f}ms"]
        for ch in (2,8,32):
            a32 = by.get((fmt,M,N,K,ch,"fp32")); a16 = by.get((fmt,M,N,K,ch,"fp16"))
            if a32: parts.append(f"  x{ch} fp32 rel={a32['rel_l2']:.3g} t={a32['total_ms']/nat['total_ms']:.2f}x")
            if a16: parts.append(f"  x{ch} fp16 rel={a16['rel_l2']:.3g} t={a16['total_ms']/nat['total_ms']:.2f}x")
        print(" | ".join(parts), flush=True)
print("ANALYZE F9 DONE", flush=True)
