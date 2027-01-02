#!/usr/bin/env python3
"""Auth campaign - precompute damaged BIG bed (Qwen3-4B-Instruct-2507).
Same construction as the small-bed precompute (v3): stream shards,
replace every projection Linear weight (model.layers.* *_proj.weight,
2D) with its quantize->dequantize image from authkit (fp64 math,
stored fp32), everything else untouched, shard layout + index
mirrored, DONE marker per candidate (resume-safe). Embeddings / norms
/ biases never touched; the tied lm_head rides with the clean
embedding. Desktop headroom rule: niced, OMP/MKL capped at 8.
"""
import glob, json, os, shutil, sys, time

os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

CFG = {
 "bed": "/mnt/nvme-stage/auth-models/Qwen3-4B-Instruct-2507",
 "damaged_root": "/mnt/nvme-stage/auth-work/damaged/big",
 "label": "9070 XT (gfx1201)",
 "bed_label": "big bed"
}

if os.environ.get("AUTH_REEXEC") != "1":
    os.environ["AUTH_REEXEC"] = "1"
    os.environ["PYTHONPATH"] = "/mnt/nvme-stage/auth-work/libs1201"
    os.execv("~/torch1201-venv/bin/python",
             ["~/torch1201-venv/bin/python",
              os.path.abspath(__file__)])

sys.path.insert(0, "~/amd-tools")

ACT = "~/joe-link/activity.json"

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def activity(working_on, progress):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": CFG["label"], "working_on": working_on,
                       "started": time.strftime("%I:%M %p"),
                       "state": "running", "progress": progress}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

def mem_avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6
    return -1

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import authkit

BED = CFG["bed"]
ROOT = CFG["damaged_root"]
os.makedirs(ROOT, exist_ok=True)
shards = sorted(glob.glob(BED + "/*.safetensors"))
hb(f"bed {BED}: shards {[os.path.basename(s) for s in shards]}")

def is_projection(k, t):
    return (k.startswith("model.layers.") and k.endswith("_proj.weight")
            and t.dim() == 2)

TOTAL = 0
for shard in shards:
    with safe_open(shard, framework="pt") as f:
        for k in f.keys():
            if (k.startswith("model.layers.")
                    and k.endswith("_proj.weight")
                    and len(f.get_slice(k).get_shape()) == 2):
                TOTAL += 1
hb(f"projection matrices in bed: {TOTAL}")

for cand in authkit.CANDIDATE_ORDER:
    outdir = os.path.join(ROOT, cand)
    if os.path.exists(os.path.join(outdir, "DONE")):
        hb(f"{cand}: already done, skip")
        continue
    os.makedirs(outdir, exist_ok=True)
    hb(f"{cand}: start (MemAvailable {mem_avail_gb():.1f} GB)")
    activity(f"precompute — {cand}, {CFG['bed_label']}",
             f"matrix 0 of {TOTAL}")
    n_dmg = 0
    for shard in shards:
        sd = load_file(shard)
        out = {}
        for k, t in sd.items():
            if is_projection(k, t):
                w = t.float().numpy().astype(np.float64)
                q = authkit.quantize_matrix(w, cand)
                out[k] = torch.from_numpy(q.astype(np.float32))
                n_dmg += 1
                if n_dmg % 20 == 0:
                    hb(f"{cand}: {n_dmg} matrices damaged")
                    activity(f"precompute — {cand}, {CFG['bed_label']}",
                             f"matrix {n_dmg} of {TOTAL}")
            else:
                out[k] = t
        save_file(out, os.path.join(outdir, os.path.basename(shard)),
                  metadata={"format": "pt"})
        del sd, out
        hb(f"{cand}: shard {os.path.basename(shard)} written")
    for f in os.listdir(BED):
        src = os.path.join(BED, f)
        if not f.endswith(".safetensors") and os.path.isfile(src):
            shutil.copy(src, os.path.join(outdir, f))
    with open(os.path.join(outdir, "DONE"), "w") as f:
        f.write(cand + "\n")
    hb(f"{cand}: DONE ({n_dmg} matrices, MemAvailable "
       f"{mem_avail_gb():.1f} GB)")
activity("precompute — big bed complete", "done")
hb("precompute complete")
