# cleanup-3-firecut-out.py -- Cory's cleanup, action 3.
# Delete the CONTENTS of D:\YourProject\Firecut\out only.
# The out folder itself stays; nothing else in Firecut is touched.
# ASCII only.
import os
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = r"D:\YourProject\Firecut\out"


def free_gb(letter):
    total, used, free = shutil.disk_usage(letter + ":\\")
    return free / 1e9


def dir_size(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


if not os.path.isdir(OUT):
    print("ABORT: out folder not found:", OUT, flush=True)
    sys.exit(0)

before = dir_size(OUT)
print(f"before: out size {before/1e9:.2f} GB; "
      f"D: free {free_gb('D'):.2f} GB", flush=True)

deleted, failed = [], []
for name in sorted(os.listdir(OUT)):
    p = os.path.join(OUT, name)
    try:
        if os.path.isdir(p) and not os.path.islink(p):
            sz = dir_size(p)
            shutil.rmtree(p)
        else:
            sz = os.path.getsize(p)
            os.remove(p)
        deleted.append((p, sz))
        print(f"  DELETED> {p} ({sz/1e9:.3f} GB)", flush=True)
    except Exception as e:
        failed.append((p, repr(e)))
        print(f"  DELETE FAILED> {p} | {e!r}", flush=True)

after = dir_size(OUT)
print(f"deleted entries: {len(deleted)}; failed: {len(failed)}",
      flush=True)
print(f"after: out size {after/1e9:.3f} GB; "
      f"out folder exists: {os.path.isdir(OUT)}; "
      f"D: free {free_gb('D'):.2f} GB", flush=True)
print("FIRECUT OUT DONE", flush=True)
