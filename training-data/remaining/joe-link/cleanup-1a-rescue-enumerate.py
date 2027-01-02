# cleanup-1a-rescue-enumerate.py -- Cory's cleanup, action 1 part A.
# 1) Move every image file in Downloads (recursive) to
#    Pictures\From Downloads 2026-11-29, collision-safe.
# 2) Enumerate everything REMAINING in Downloads (top level,
#    names + sizes) and print it as the deletion list.
# NO deletions in this job. ASCII only.
import os
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DL = r"~\Downloads"
DEST = r"~\Pictures\From Downloads 2026-11-29"
EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp",
        ".tif", ".tiff", ".heic", ".avif", ".svg", ".ico"}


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


print(f"BASELINE free: C: {free_gb('C'):.2f} GB, "
      f"D: {free_gb('D'):.2f} GB", flush=True)

os.makedirs(DEST, exist_ok=True)
print("dest ready:", DEST, flush=True)

images = []
for root, dirs, files in os.walk(DL):
    for f in files:
        if os.path.splitext(f)[1].lower() in EXTS:
            images.append(os.path.join(root, f))
print(f"images found: {len(images)}", flush=True)

moved, failed = [], []
moved_bytes = 0
for src in images:
    base = os.path.basename(src)
    stem, ext = os.path.splitext(base)
    target = os.path.join(DEST, base)
    n = 2
    while os.path.exists(target):
        target = os.path.join(DEST, f"{stem} ({n}){ext}")
        n += 1
    try:
        sz = os.path.getsize(src)
        shutil.move(src, target)
        moved.append(target)
        moved_bytes += sz
    except Exception as e:
        failed.append((src, repr(e)))
print(f"MOVED: {len(moved)} files, {moved_bytes/1e9:.3f} GB",
      flush=True)
for t in moved:
    print("  MOVED>", t, flush=True)
for s, e in failed:
    print("  MOVE FAILED>", s, "|", e, flush=True)

# verify a sample of landed files exist
missing = [t for t in moved if not os.path.exists(t)]
print(f"verify: {len(moved) - len(missing)}/{len(moved)} "
      f"present in dest; missing: {len(missing)}", flush=True)

print("=== REMAINING IN DOWNLOADS (deletion list) ===", flush=True)
remaining = sorted(os.listdir(DL))
total_rem = 0
for name in remaining:
    p = os.path.join(DL, name)
    if os.path.isdir(p) and not os.path.islink(p):
        sz = dir_size(p)
        kind = "DIR"
    else:
        try:
            sz = os.path.getsize(p)
        except OSError:
            sz = -1
        kind = "FILE"
    total_rem += max(sz, 0)
    print(f"ENTRY|{kind}|{sz}|{p}", flush=True)
print(f"=== {len(remaining)} entries, "
      f"{total_rem/1e9:.2f} GB total ===", flush=True)
print("RESCUE+ENUMERATE DONE", flush=True)
