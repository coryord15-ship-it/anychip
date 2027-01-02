#!/usr/bin/env python3
"""Cleanup under Cory's Dec 13, 1:27 AM authorization: inventory the
NVMe staging, delete ONLY the pruned candidates' Phase-1 damaged sets
(blk_int4el_b16_fp16, B4-X1, F4-X1 — pruned from all future runs by
the 1:22 AM test-pruning order; their records live in results/ and
stay). Everything else is inventoried and KEPT. Also reports the F16
master's tensor counts for the milestone drop.
"""
import json, os, shutil, sys, time

os.nice(10)
sys.path.insert(0, "~/src/llama.cpp/gguf-py")
W = "/mnt/nvme-stage/auth-work"
PRUNED = ["blk_int4el_b16_fp16", "B4-X1", "F4-X1"]

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def dir_gb(p):
    tot = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot / 1e9

def free_gb():
    st = os.statvfs("/mnt/nvme-stage")
    return st.f_bavail * st.f_frsize / 1e9

hb(f"nvme free before: {free_gb():.1f} GB")
hb("=== inventory: damaged/ ===")
removed = []
for sub in sorted(os.listdir(f"{W}/damaged")):
    p = f"{W}/damaged/{sub}"
    if not os.path.isdir(p):
        continue
    for cand in sorted(os.listdir(p)):
        cp = os.path.join(p, cand)
        if os.path.isdir(cp):
            sz = dir_gb(cp)
            tag = ""
            if cand in PRUNED:
                shutil.rmtree(cp)
                removed.append((f"damaged/{sub}/{cand}", round(sz, 2)))
                tag = " -> DELETED (pruned candidate)"
            hb(f"damaged/{sub}/{cand}: {sz:.2f} GB{tag}")
hb("=== inventory: kept top level ===")
for name in sorted(os.listdir(W)):
    p = os.path.join(W, name)
    if os.path.isdir(p) and name != "damaged":
        hb(f"{name}/: {dir_gb(p):.2f} GB (kept)")
    elif os.path.isfile(p):
        hb(f"{name}: {os.path.getsize(p)/1e9:.3f} GB (kept)")
hb(f"=== phase2/ ===")
for name in sorted(os.listdir(f"{W}/phase2")):
    p = f"{W}/phase2/{name}"
    if os.path.isfile(p):
        hb(f"phase2/{name}: {os.path.getsize(p)/1e9:.2f} GB")
hb(f"nvme free after: {free_gb():.1f} GB")
hb(f"removed: {removed}")

hb("=== F16 master tensor counts ===")
from gguf import GGUFReader
r = GGUFReader(f"{W}/phase2/qwen4-f16.gguf")
SKIP = {"token_embd.weight", "output.weight"}
dmg = [t for t in r.tensors if t.name not in SKIP
       and "weight" in t.name and len(t.shape) >= 2]
print(json.dumps({
    "tensors_total": len(r.tensors),
    "damage_set": len(dmg),
    "removed": removed,
    "nvme_free_gb": round(free_gb(), 1),
}, indent=1), flush=True)
print("=== done ===")
