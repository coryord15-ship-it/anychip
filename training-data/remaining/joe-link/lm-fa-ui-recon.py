# lm-fa-ui-recon.py -- Locate LM Studio's app code:
# list the install tree (3 levels, names+sizes) so the
# bundle file(s) to string-scan can be named exactly.
# Read-only, compact output. ASCII only.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
ROOTS = [r"C:\Program Files\LM Studio",
         os.path.join(USER, "AppData", "Local",
                      "Programs", "LM Studio")]


def tree(root, depth=0, max_depth=3):
    if depth > max_depth:
        return
    try:
        names = sorted(os.listdir(root))
    except OSError as e:
        print("  " * depth + f"(unreadable: {e})",
              flush=True)
        return
    for name in names:
        p = os.path.join(root, name)
        pad = "  " * depth
        if os.path.isdir(p):
            print(f"{pad}[DIR] {name}", flush=True)
            tree(p, depth + 1, max_depth)
        else:
            try:
                sz = os.path.getsize(p)
            except OSError:
                sz = -1
            print(f"{pad}{name} ({sz})", flush=True)


for r in ROOTS:
    print(f"=== {r} exists={os.path.exists(r)} ===",
          flush=True)
    if os.path.isdir(r):
        tree(r)
print("LM-FA-UI-RECON DONE", flush=True)
