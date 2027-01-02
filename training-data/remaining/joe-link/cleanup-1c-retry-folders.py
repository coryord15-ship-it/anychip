# cleanup-1c-retry-folders.py -- retry the two enumerated
# Downloads folders that failed with Access denied, clearing
# read-only bits on retry (standard rmtree onexc handling).
# Exactly two paths, both on Cory's enumerated deletion list.
# No process kills. ASCII only.
import os
import shutil
import stat
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TARGETS = [
    r"~\Downloads\ComfyUI_windows_portable_amd",
    r"~\Downloads\Project",
]
DL = r"~\Downloads"
stuck = []


def onexc(func, path, exc):
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        func(path)
        print("  RETRY-OK after chmod>", path, flush=True)
    except Exception as e2:
        stuck.append((path, repr(exc), repr(e2)))
        print("  STUCK>", path, "|", repr(exc), "|", repr(e2),
              flush=True)


for t in TARGETS:
    print("target:", t, "exists:", os.path.isdir(t), flush=True)
    if os.path.isdir(t):
        shutil.rmtree(t, onexc=onexc)
    print("  gone:", not os.path.exists(t), flush=True)

left = sorted(os.listdir(DL)) if os.path.isdir(DL) else ["<gone>"]
print(f"Downloads remaining entries: {len(left)}", flush=True)
for name in left:
    print("  LEFT>", name, flush=True)
total, used, free = shutil.disk_usage("C:\\")
print(f"C: free now: {free/1e9:.2f} GB", flush=True)
print(f"stuck files: {len(stuck)}", flush=True)
print("RETRY DONE", flush=True)
