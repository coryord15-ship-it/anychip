import json, os
for f in ("f4.jsonl",):
    P = os.path.expanduser("~/fp8-hammer/results/" + f)
    print(f, "exists:", os.path.exists(P), "size:", os.path.getsize(P) if os.path.exists(P) else None, flush=True)
    if os.path.exists(P):
        lines = open(P).readlines()
        print("lines:", len(lines), flush=True)
        for ln in lines[:3]: print(ln[:300], flush=True)
        modes = {}
        for ln in lines:
            try: r = json.loads(ln); modes[r.get("mode")] = modes.get(r.get("mode"), 0) + 1
            except Exception as e: print("bad line", e, flush=True)
        print("modes:", modes, flush=True)
print("PEEK DONE", flush=True)
