# batch1-envvar4.py -- READ-ONLY inspection of LM
# Studio's load configuration for the Q3, after
# batch1-envvar3 proved the JIT load failure is a
# load-parameters problem (log: "n_gpu_layers already
# set by user to 42" + a 20992 MiB KV allocation that
# cannot fit the 16 GB card), identical with and
# without ROCBLAS_USE_HIPBLASLT=0.
# Dumps: every user-concrete-model-default-config
# file, plus any settings JSON mentioning context /
# offload / gpu. No writes. ASCII only.
import glob
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
BASE = os.path.join(USER, ".lmstudio")

print("=== concrete model configs ===", flush=True)
cfg_root = os.path.join(
    BASE, ".internal",
    "user-concrete-model-default-config")
for p in sorted(glob.glob(os.path.join(cfg_root, "**",
                                       "*.json"),
                          recursive=True)):
    print(f"--- {p} ---", flush=True)
    try:
        with open(p, errors="replace") as f:
            print(f.read()[:3000], flush=True)
    except OSError as e:
        print("  read failed:", repr(e), flush=True)

print("\n=== other config dirs ===", flush=True)
for pat in (".internal/*.json", "*.json",
            "settings/*.json", "config/*.json"):
    for p in sorted(glob.glob(os.path.join(BASE, pat))):
        print("  file:", p, os.path.getsize(p), flush=True)

print("\n=== grep load-relevant keys in .internal ===",
      flush=True)
keys = ("context", "offload", "gpu", "gpuLayers",
        "n_gpu", "ratio")
for p in sorted(glob.glob(os.path.join(
        BASE, ".internal", "**", "*.json"), recursive=True)):
    try:
        with open(p, errors="replace") as f:
            text = f.read()
    except OSError:
        continue
    hits = [ln.strip()[:200] for ln in text.splitlines()
            if any(k in ln.lower() for k in keys)]
    if hits:
        print(f"--- {p} ---", flush=True)
        for h in hits[:30]:
            print("  ", h, flush=True)
print("BATCH1-ENVVAR4 DONE", flush=True)
