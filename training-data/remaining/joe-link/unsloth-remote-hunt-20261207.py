import os, re, json

out = {}
HOME = r"~"
STUDIO = os.path.join(HOME, ".unsloth", "studio")
PKG = os.path.join(STUDIO, "unsloth_studio")
DESKTOP_LOCAL = os.path.join(HOME, "AppData", "Local", "Unsloth Studio (Desktop)")
DESKTOP_ROAM = os.path.join(HOME, "AppData", "Roaming", "Unsloth Studio (Desktop)")

# 1) Map of Studio's own top levels (skip bundled venvs / library trees)
def top_map(root, depth=2):
    lines = []
    if not os.path.isdir(root):
        return ["(missing) " + root]
    base_depth = root.rstrip("\\").count("\\")
    for dirpath, dirnames, filenames in os.walk(root):
        d = dirpath.count("\\") - base_depth
        if d >= depth:
            dirnames[:] = []
        dirnames[:] = [x for x in dirnames
                       if not x.startswith(".venv") and x not in
                       ("Lib", "site-packages", "node_modules", "__pycache__")]
        rel = dirpath.replace(HOME, "~")
        for fn in sorted(filenames)[:40]:
            try:
                sz = os.path.getsize(os.path.join(dirpath, fn))
            except Exception:
                sz = -1
            lines.append(rel + "\\" + fn + " (" + str(sz) + " B)")
        if len(lines) >= 120:
            break
    return lines

out["studio_top"] = top_map(STUDIO)
out["desktop_local_top"] = top_map(DESKTOP_LOCAL)
out["desktop_roam_top"] = top_map(DESKTOP_ROAM)

# 2) Grep Studio's OWN code and app data for the remote-control setting
PATTERNS = [
    ("remote", re.compile(r"remote", re.I)),
    ("loopback", re.compile(r"127\.0\.0\.1")),
    ("wildcard", re.compile(r"0\.0\.0\.0")),
    ("host_key", re.compile(r"[\"']host[\"']\s*[:=]|host\s*=\s*[\"']", re.I)),
    ("lan", re.compile(r"allow_lan|lan_access|serve.*network|network.*access", re.I)),
]
GREPPABLE = (".py", ".json", ".yaml", ".yml", ".toml", ".ini", ".env", ".js", ".ts")
GREPPABLE_BIN = (".log", ".ldb")  # Electron local-storage / leveldb in app data only

hits = []
scanned = 0

def grep_tree(root, exts, max_files, max_size):
    global scanned
    if not os.path.isdir(root):
        return
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [x for x in dirnames
                       if not x.startswith(".venv") and x not in
                       ("Lib", "site-packages", "node_modules", "__pycache__",
                        "llama.cpp", "models", "cache")]
        for fn in filenames:
            if count >= max_files or len(hits) >= 80:
                return
            if not fn.lower().endswith(exts):
                continue
            path = os.path.join(dirpath, fn)
            try:
                if os.path.getsize(path) > max_size:
                    continue
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    count += 1
                    scanned += 1
                    for lineno, line in enumerate(f, 1):
                        for tag, pat in PATTERNS:
                            if pat.search(line):
                                hits.append(path.replace(HOME, "~") + ":" + str(lineno)
                                            + " [" + tag + "] " + line.strip()[:170])
                                break
                        if len(hits) >= 80:
                            break
            except Exception:
                continue

# Studio's own package code (not Lib/site-packages: walk PKG root files and its
# immediate subpackages, skipping Lib/Scripts via the dir filter above)
grep_tree(PKG, GREPPABLE, 400, 2_000_000)
# Studio root-level files (settings, state)
grep_tree(STUDIO, GREPPABLE, 60, 2_000_000)
# Desktop app data (settings may live in Electron storage)
grep_tree(DESKTOP_ROAM, GREPPABLE + GREPPABLE_BIN, 200, 5_000_000)
grep_tree(DESKTOP_LOCAL, GREPPABLE + GREPPABLE_BIN, 200, 5_000_000)

out["files_scanned"] = scanned
out["hits"] = hits if hits else "(none)"
print(json.dumps(out, indent=1))
