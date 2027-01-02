# gdr-inventory.py -- list the gpu-driver-research project
# (depth 3, names + sizes) to find the original kernel-selection
# harness from the November #16604 work.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"D:\YourProject\gpu-driver-research"

if not os.path.isdir(ROOT):
    print(f"NOT FOUND: {ROOT}", flush=True)
    sys.exit(0)

count = 0
for dirpath, dirnames, filenames in os.walk(ROOT):
    depth = dirpath[len(ROOT):].count(os.sep)
    if depth > 3:
        dirnames[:] = []
        continue
    dirnames[:] = [d for d in dirnames
                   if d not in ("node_modules", ".git", "__pycache__")]
    for name in sorted(filenames):
        p = os.path.join(dirpath, name)
        try:
            sz = os.path.getsize(p)
        except OSError:
            sz = -1
        print(f"   {p} ({sz})", flush=True)
        count += 1
        if count > 220:
            print("   ... (truncated)", flush=True)
            sys.exit(0)
print("INVENTORY DONE", flush=True)
