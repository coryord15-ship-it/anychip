# Recon 2 (tight): script files only (.bat/.cmd/.ps1/.sh/.py), no JSON/txt.
# Print ONLY path + the cpu-moe / llama-server lines. Also find any file
# with 'qtip' in its name on D:\ and in the Windows user profile.
import json, os

EXTS = {".bat", ".cmd", ".ps1", ".sh", ".py"}
NEEDLES = ["n-cpu-moe", "n_cpu_moe"]
hits = []
qtip_named = []

def scan_file(path):
    try:
        if os.path.getsize(path) > 500_000:
            return
        with open(path, "r", errors="ignore") as f:
            text = f.read()
    except Exception:
        return
    low = text.lower()
    if "llama-server" in low and any(n in low for n in NEEDLES):
        lines = [ln.strip()[:300] for ln in text.splitlines()
                 if any(n in ln.lower() for n in NEEDLES)]
        hits.append({"path": path, "moe_lines": lines[:6]})

def walk(root, max_depth, skip_names):
    if not os.path.isdir(root):
        return
    base_depth = root.rstrip("\\").count("\\")
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath.rstrip("\\").count("\\") - base_depth
        dirnames[:] = [d for d in dirnames if d.lower() not in skip_names]
        if depth >= max_depth:
            dirnames[:] = []
        for fn in filenames:
            low = fn.lower()
            if "qtip" in low or "q-tip" in low:
                qtip_named.append(os.path.join(dirpath, fn))
            if os.path.splitext(low)[1] in EXTS:
                scan_file(os.path.join(dirpath, fn))

SKIP = {"models", "node_modules", ".git", "__pycache__", "jobs",
        "$recycle.bin", "system volume information"}
walk(r"D:\tools", 5, SKIP)
walk(r"~", 5, SKIP)
walk(r"D:\\", 3, SKIP)
walk(r"D:\Dropbox\Dropbox\joe-link", 1, SKIP)  # agent home only, not jobs/

print("RESULT " + json.dumps({"script_hits": hits, "qtip_named": qtip_named}))
