# lm-find-gpu-config.py -- find where LM Studio saved the 30B's
# forced GPU-layers setting. Greps .lmstudio JSONs for offload
# keys and lists the config-presets folder.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"~\.lmstudio"
KEYS = ("n_gpu_layers", "gpuLayers", "gpu_offload", "offload",
        "num_gpu_layers", "main_gpu")

print("=== config-presets folder ===", flush=True)
cp = os.path.join(ROOT, "config-presets")
if os.path.isdir(cp):
    for dirpath, _dn, fn in os.walk(cp):
        for name in fn:
            p = os.path.join(dirpath, name)
            try:
                print(f"   {p} ({os.path.getsize(p)} bytes)",
                      flush=True)
            except OSError:
                print(f"   {p}", flush=True)

print("\n=== JSON files containing an offload key ===", flush=True)
found = 0
for dirpath, _dn, fn in os.walk(ROOT):
    depth = dirpath[len(ROOT):].count(os.sep)
    if depth > 4:
        continue
    for name in fn:
        if not name.endswith(".json"):
            continue
        p = os.path.join(dirpath, name)
        try:
            if os.path.getsize(p) > 1000000:
                continue
            with open(p, "r", errors="replace") as f:
                data = f.read()
        except OSError:
            continue
        for k in KEYS:
            i = data.find(k)
            if i >= 0:
                print(f"--- {p}  [key: {k}]", flush=True)
                print(data[max(0, i - 350):i + 350], flush=True)
                found += 1
                break
        if found >= 10:
            break
    if found >= 10:
        break
if found == 0:
    print("   (no offload key found in .lmstudio JSONs)", flush=True)
print("\nFIND DONE", flush=True)
