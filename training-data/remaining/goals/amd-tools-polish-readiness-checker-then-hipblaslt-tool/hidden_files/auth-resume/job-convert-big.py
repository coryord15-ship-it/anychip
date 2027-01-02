#!/usr/bin/env python3
"""Conversion (paced): tensor-streaming fp32->fp16 cast of the damaged
BIG bed into damaged/big-fp16, 15 s pauses between shards (the
systemd-oomd lesson from the small-bed conversion). Only projection
weights are cast; everything else keeps its stored dtype. DONE marker
per candidate (resume-safe). Desktop headroom rule: niced.
"""
import glob, json, os, shutil, time

os.nice(10)

ACT = "~/joe-link/activity.json"

def activity(progress, state="running"):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "9070 XT (gfx1201)",
                       "working_on": "convert — big bed",
                       "started": time.strftime("%I:%M %p"),
                       "state": state, "progress": progress}, f)
    except Exception:
        pass

if os.environ.get("AUTH_REEXEC") != "1":
    os.environ["AUTH_REEXEC"] = "1"
    os.environ["PYTHONPATH"] = "/mnt/nvme-stage/auth-work/libs1201"
    os.execv("~/torch1201-venv/bin/python",
             ["~/torch1201-venv/bin/python",
              os.path.abspath(__file__)])

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = "/mnt/nvme-stage/auth-work/damaged/big"
DST = "/mnt/nvme-stage/auth-work/damaged/big-fp16"
CANDS = ["f16_e4m11", "blk_int8el_b16_fp16", "B8-X2", "B8-X1",
         "blk_f8_e4m3_b32_fp16", "blk_int4el_b16_fp16", "B4-X1", "F4-X1"]
for cand in CANDS:
    srcdir = os.path.join(SRC, cand)
    dstdir = os.path.join(DST, cand)
    if os.path.exists(os.path.join(dstdir, "DONE")):
        hb(f"{cand}: already converted, skip")
        continue
    os.makedirs(dstdir, exist_ok=True)
    for shard in sorted(glob.glob(srcdir + "/*.safetensors")):
        out = {}
        with safe_open(shard, framework="pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if (k.startswith("model.layers.")
                        and k.endswith("_proj.weight") and t.dim() == 2):
                    out[k] = t.to(torch.float16)
                else:
                    out[k] = t
        save_file(out, os.path.join(dstdir, os.path.basename(shard)),
                  metadata={"format": "pt"})
        del out
        hb(f"{cand}: {os.path.basename(shard)} converted; pause 15s")
        activity(f"{cand}: {os.path.basename(shard)} converted; pause 15s")
        time.sleep(15)
    for f in os.listdir(srcdir):
        p = os.path.join(srcdir, f)
        if not f.endswith(".safetensors") and os.path.isfile(p):
            shutil.copy(p, os.path.join(dstdir, f))
    open(os.path.join(dstdir, "DONE"), "w").write(cand + "\n")
    hb(f"{cand}: DONE")
    activity(f"{cand}: DONE")
activity("convert complete", state="done")
hb("convert big complete")
