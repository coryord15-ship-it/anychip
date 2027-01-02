import os, re, json

out = {}
HOME = r"~"

# Roots to hunt in: Unsloth's data dir (Studio backend + configs) and the
# desktop app's install folder. llama.cpp subtree excluded -- it is the
# inference engine, not Studio's server config.
ROOTS = [
    os.path.join(HOME, ".unsloth"),
    os.path.join(HOME, "AppData", "Local", "Unsloth Studio (Desktop)"),
    os.path.join(HOME, "AppData", "Roaming", "Unsloth Studio (Desktop)"),
]
SKIP_DIRS = {"node_modules", ".git", "__pycache__", "llama.cpp", "models",
             "checkpoints", "outputs", "cache"}
GREPPABLE = (".py", ".json", ".yaml", ".yml", ".toml", ".ini", ".env", ".txt", ".js")
CONFIG_NAMES = ("config", "setting", "pref", ".env")

PATTERNS = [
    ("loopback", re.compile(r"127\.0\.0\.1")),
    ("wildcard", re.compile(r"0\.0\.0\.0")),
    ("uvicorn", re.compile(r"uvicorn\.run|app\.run\(|hypercorn|granian")),
    ("host_arg", re.compile(r"host\s*[:=]", re.I)),
    ("env_host", re.compile(r"environ\[?[\"'][A-Z_]*(HOST|BIND|LISTEN|PORT)[A-Z_]*[\"']|getenv\([\"'][A-Z_]*(HOST|BIND|LISTEN|PORT)", re.I)),
    ("port8888", re.compile(r"8888")),
]

config_files = []
grep_hits = []
files_scanned = 0
MAX_FILES = 600
MAX_HITS = 70

for root in ROOTS:
    if not os.path.isdir(root):
        continue
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            low = fn.lower()
            path = os.path.join(dirpath, fn)
            if any(k in low for k in CONFIG_NAMES) and low.endswith(GREPPABLE):
                try:
                    config_files.append(path + " (" + str(os.path.getsize(path)) + " B)")
                except Exception:
                    config_files.append(path)
            if files_scanned >= MAX_FILES or len(grep_hits) >= MAX_HITS:
                continue
            if not low.endswith(GREPPABLE):
                continue
            try:
                if os.path.getsize(path) > 2_000_000:
                    continue
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    files_scanned += 1
                    for lineno, line in enumerate(f, 1):
                        for tag, pat in PATTERNS:
                            if pat.search(line):
                                grep_hits.append(
                                    path.replace(HOME, "~") + ":" + str(lineno)
                                    + " [" + tag + "] " + line.strip()[:160])
                                break
                        if len(grep_hits) >= MAX_HITS:
                            break
            except Exception:
                continue

out["config_files"] = config_files[:60] if config_files else "(none found)"
out["files_scanned"] = files_scanned
out["grep_hits"] = grep_hits if grep_hits else "(none)"

print(json.dumps(out, indent=1))
