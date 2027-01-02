import os, json

CONFIG = __CFG__  # unused

SH = r"D:\our-exl3\doors\glimmer\shadow"
man = json.load(open(os.path.join(SH, "manifest-pass.json")))
print("PASS_MANIFEST_ENTRIES", len(man), flush=True)
te = man.get("token_embd.weight")
print("TOKEN_EMBD_ENTRY", json.dumps(te) if te else "MISSING", flush=True)
if te and te.get("part"):
    p = te["part"]
    print("TOKEN_EMBD_PART_EXISTS", os.path.exists(p), "SIZE", os.path.getsize(p) if os.path.exists(p) else -1, flush=True)
parts = os.path.join(SH, "parts")
files = os.listdir(parts) if os.path.exists(parts) else []
tot = sum(os.path.getsize(os.path.join(parts, f)) for f in files)
print("PARTS_COUNT", len(files), "PARTS_TOTAL_GB", round(tot / 1e9, 2), flush=True)
for s in range(12):
    mp = os.path.join(SH, f"manifest-{s}.json")
    if os.path.exists(mp):
        m = json.load(open(mp))
        print(f"SHARD{s}_DONE", len(m), "PARAMS", sum(v['params'] for v in m.values()), flush=True)
print("=== VERIFY DONE ===", flush=True)
