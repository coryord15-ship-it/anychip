# Recon: find Q-tip's standing launch config on the PC.
# Look for script/config files that carry the llama-server launch line
# (--n-cpu-moe / n_cpu_moe), plus any launch-profiles folders.
import json, os

EXTS = {".bat", ".cmd", ".ps1", ".sh", ".py", ".txt", ".json", ".yaml", ".yml", ".ini", ".cfg"}
NEEDLES = ["n-cpu-moe", "n_cpu_moe", "cpu-moe", "cpu_moe"]
hits = []
launch_dirs = []

def scan_file(path):
    try:
        if os.path.getsize(path) > 2_000_000:
            return
        with open(path, "r", errors="ignore") as f:
            text = f.read()
    except Exception:
        return
    low = text.lower()
    if "llama-server" in low and any(n in low for n in NEEDLES):
        lines = [ln.strip() for ln in text.splitlines()
                 if any(n in ln.lower() for n in NEEDLES) or "llama-server" in ln.lower()]
        hits.append({"path": path, "lines": lines[:12]})

def walk(root, max_depth):
    if not os.path.isdir(root):
        return
    base_depth = root.rstrip("\\").count("\\")
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath.rstrip("\\").count("\\") - base_depth
        if "launch-profiles" in os.path.basename(dirpath).lower():
            launch_dirs.append(dirpath)
        # prune heavy / irrelevant trees
        skip = {"models", "node_modules", ".git", "__pycache__", "jobs"}
        dirnames[:] = [d for d in dirnames if d.lower() not in skip]
        if depth >= max_depth:
            dirnames[:] = []
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in EXTS:
                scan_file(os.path.join(dirpath, fn))

for root, depth in [(r"D:\tools", 4), (r"~", 4), (r"D:\\", 2),
                    (r"D:\Dropbox\Dropbox", 2)]:
    walk(root, depth)

print("RESULT " + json.dumps({"hits": hits, "launch_dirs": launch_dirs}))
# also: top-level listings for orientation
for d in [r"D:\\", r"~\Desktop", r"D:\tools"]:
    try:
        print("LIST " + d + " :: " + " | ".join(sorted(os.listdir(d))[:60]))
    except Exception as e:
        print("LIST " + d + " :: ERR " + str(e))
