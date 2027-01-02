# cleanup-1a2-listfile.py -- re-enumerate Downloads top level
# (post-rescue; nothing else has touched it) and write the exact
# deletion list to a file on the PC for the delete job to consume.
# Cross-check against job 1a: expect 191 entries, 54.76 GB.
# Also measures the rescued-images destination folder.
# NO deletions. ASCII only.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DL = r"~\Downloads"
DEST = r"~\Pictures\From Downloads 2026-11-29"
LISTFILE = r"~\Downloads-DELETE-LIST.txt"


def dir_size(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


names = sorted(os.listdir(DL))
total = 0
with open(LISTFILE, "w", encoding="utf-8") as fh:
    for name in names:
        p = os.path.join(DL, name)
        if os.path.isdir(p) and not os.path.islink(p):
            sz = dir_size(p)
        else:
            try:
                sz = os.path.getsize(p)
            except OSError:
                sz = -1
        total += max(sz, 0)
        fh.write(p + "\n")
print(f"entries: {len(names)}; total: {total/1e9:.2f} GB "
      f"({total} bytes)", flush=True)
print("list written:", LISTFILE, flush=True)

cnt = 0
dsz = 0
for root, dirs, files in os.walk(DEST):
    for f in files:
        cnt += 1
        try:
            dsz += os.path.getsize(os.path.join(root, f))
        except OSError:
            pass
print(f"rescued dest: {cnt} files, {dsz/1e9:.3f} GB "
      f"({dsz} bytes)", flush=True)
print("LISTFILE DONE", flush=True)
