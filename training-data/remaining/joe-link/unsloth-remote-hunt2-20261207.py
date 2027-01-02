import os, re, json, sqlite3

out = {}
HOME = r"~"
STUDIO = os.path.join(HOME, ".unsloth", "studio")
SP = os.path.join(STUDIO, "unsloth_studio", "Lib", "site-packages")

PATTERNS = [
    ("remote", re.compile(r"remote", re.I)),
    ("tunnel", re.compile(r"tunnel|cloudflar|trycloudflare", re.I)),
    ("loopback", re.compile(r"127\.0\.0\.1")),
    ("wildcard", re.compile(r"0\.0\.0\.0")),
]
GREPPABLE = (".py", ".json", ".yaml", ".yml", ".toml", ".js")

hits = []
scanned = 0

def grep_file(path, max_size=2_000_000):
    global scanned
    try:
        if os.path.getsize(path) > max_size:
            return
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            scanned += 1
            for lineno, line in enumerate(f, 1):
                for tag, pat in PATTERNS:
                    if pat.search(line):
                        hits.append(path.replace(HOME, "~") + ":" + str(lineno)
                                    + " [" + tag + "] " + line.strip()[:170])
                        break
                if len(hits) >= 80:
                    return
    except Exception:
        return

# 1) Unsloth's own packages inside site-packages (names starting with 'unsloth')
pkg_dirs = []
if os.path.isdir(SP):
    for name in sorted(os.listdir(SP)):
        if name.lower().startswith("unsloth"):
            pkg_dirs.append(name)
            full = os.path.join(SP, name)
            if os.path.isdir(full):
                for dirpath, dirnames, filenames in os.walk(full):
                    dirnames[:] = [d for d in dirnames if d != "__pycache__"]
                    for fn in filenames:
                        if fn.lower().endswith(GREPPABLE):
                            grep_file(os.path.join(dirpath, fn))
                        if len(hits) >= 80:
                            break
                    if len(hits) >= 80:
                        break
            elif name.lower().endswith(GREPPABLE):
                grep_file(full)
        if len(hits) >= 80:
            break
out["unsloth_packages"] = pkg_dirs if pkg_dirs else "(none)"

# 2) Studio logs: feature state is often printed at startup
logs_dir = os.path.join(STUDIO, "logs")
if os.path.isdir(logs_dir) and len(hits) < 80:
    for dirpath, dirnames, filenames in os.walk(logs_dir):
        for fn in filenames:
            if fn.lower().endswith(".log"):
                grep_file(os.path.join(dirpath, fn), max_size=6_000_000)
            if len(hits) >= 80:
                break
        if len(hits) >= 80:
            break

out["files_scanned"] = scanned
out["hits"] = hits if hits else "(none)"

# 3) The launcher .cmd is a text file -- read it verbatim (577 B)
try:
    with open(os.path.join(STUDIO, "bin", "unsloth.cmd"), "r",
              encoding="utf-8", errors="replace") as f:
        out["unsloth_cmd"] = f.read(2000)
except Exception as ex:
    out["unsloth_cmd"] = "ERROR: " + str(ex)

# 4) studio.db SCHEMA ONLY (no row values): table names, and column names
#    for any settings-like table -- locates where the switch state lives.
try:
    db_path = os.path.join(STUDIO, "studio.db")
    con = sqlite3.connect("file:" + db_path.replace("\\", "/") + "?mode=ro", uri=True)
    cur = con.cursor()
    tables = [r[0] for r in cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    out["studio_db_tables"] = tables
    settings_cols = {}
    for t in tables:
        if any(k in t.lower() for k in ("setting", "config", "pref", "state", "kv", "meta")):
            try:
                cols = [r[1] for r in cur.execute("PRAGMA table_info(" + t + ")")]
                settings_cols[t] = cols
            except Exception:
                pass
    out["settings_like_columns"] = settings_cols
    con.close()
except Exception as ex:
    out["studio_db_tables"] = "ERROR: " + str(ex)[:200]

print(json.dumps(out, indent=1))
