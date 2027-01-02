import json, os, time

SHDIR = r"D:\our-exl3\doors\shadow"
PAIRDIR = r"D:\our-exl3\doors\pair"
PARTS = os.path.join(SHDIR, "parts")

def res(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

# all manifests: totals
grand_p = 0; grand_s = 0.0
for s in range(24):
    mp = os.path.join(SHDIR, f"manifest-{s}.json")
    if os.path.exists(mp):
        man = json.load(open(mp))
        p = sum(v["params"] for v in man.values()); sec = sum(v["seconds"] for v in man.values())
        grand_p += p; grand_s += sec
        res("manifest_total", shard=s, tensors=len(man), params=p, seconds=round(sec, 1))
    else:
        res("manifest_total", shard=s, tensors=0, params=0, seconds=0)
res("grand_total", params=grand_p, seconds=round(grand_s, 1))

for s in (7, 8):
    mp = os.path.join(SHDIR, f"manifest-{s}.json")
    man = json.load(open(mp)) if os.path.exists(mp) else {}
    for nm, v in man.items():
        pf = v.get("part", "")
        ondisk = os.path.getsize(pf) if pf and os.path.exists(pf) else -1
        res("tensor78", shard=s, name=nm, params=v["params"], seconds=round(v["seconds"], 1),
            rel_l2=round(v.get("rel_l2", -1), 5), part_len=v.get("len"), part_on_disk=ondisk)

# passthrough manifest size
mpass = os.path.join(SHDIR, "manifest-pass.json")
if os.path.exists(mpass):
    man = json.load(open(mpass))
    res("manifest_pass", tensors=len(man))

# parts dir stats
try:
    files = os.listdir(PARTS)
    res("parts_dir", files=len(files), total_gb=round(sum(os.path.getsize(os.path.join(PARTS, f)) for f in files) / 2**30, 2))
except Exception as e:
    res("parts_dir_error", err=str(e))

# pair child logs: tails
for s in (7, 8):
    lp = os.path.join(PAIRDIR, f"shard{s}.log")
    if os.path.exists(lp):
        lines = open(lp, errors="replace").read().splitlines()
        res("pairlog", shard=s, lines=len(lines))
        for line in lines:
            print(f"[PAIRLOG{s}] {line}", flush=True)
    else:
        res("pairlog_missing", shard=s)

print("PROGRESS label=door3-recon2 done=1 total=1 value=done", flush=True)
print("=== RECON2 DONE ===", flush=True)
