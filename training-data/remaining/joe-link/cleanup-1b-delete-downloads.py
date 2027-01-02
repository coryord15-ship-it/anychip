# cleanup-1b-delete-downloads.py -- Cory's cleanup, action 1 part B.
# Delete EXACTLY the paths in Downloads-DELETE-LIST.txt (the list
# enumerated by jobs 1a/1a2: 191 entries, 54,763,282,321 bytes).
# Nothing else is touched. Verify Downloads empty afterward.
# ASCII only.
import os
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DL = r"~\Downloads"
LISTFILE = r"~\Downloads-DELETE-LIST.txt"


def free_gb(letter):
    total, used, free = shutil.disk_usage(letter + ":\\")
    return free / 1e9


with open(LISTFILE, encoding="utf-8") as fh:
    paths = [ln.rstrip("\n") for ln in fh if ln.strip()]
print(f"list entries: {len(paths)}", flush=True)
bad = [p for p in paths
       if os.path.dirname(p.rstrip("\\")) != DL]
print(f"paths outside Downloads: {len(bad)}", flush=True)
if bad:
    print("ABORT: list contains non-Downloads paths", flush=True)
    for p in bad:
        print("  BAD>", p, flush=True)
    sys.exit(0)

print(f"C: free before: {free_gb('C'):.2f} GB", flush=True)
deleted, failed, missing = [], [], []
for p in paths:
    try:
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p)
            deleted.append(p)
        elif os.path.lexists(p):
            os.remove(p)
            deleted.append(p)
        else:
            missing.append(p)
    except Exception as e:
        failed.append((p, repr(e)))
print(f"deleted: {len(deleted)}; missing: {len(missing)}; "
      f"failed: {len(failed)}", flush=True)
for p in missing:
    print("  MISSING>", p, flush=True)
for p, e in failed:
    print("  DELETE FAILED>", p, "|", e, flush=True)

left = sorted(os.listdir(DL)) if os.path.isdir(DL) else ["<gone>"]
print(f"Downloads remaining entries: {len(left)}", flush=True)
for name in left:
    print("  LEFT>", name, flush=True)
print(f"C: free after: {free_gb('C'):.2f} GB", flush=True)
print("DOWNLOADS DELETE DONE", flush=True)
