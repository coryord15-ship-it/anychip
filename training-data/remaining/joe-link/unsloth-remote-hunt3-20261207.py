import os, re, json, sqlite3, subprocess

out = {}
HOME = r"~"
STUDIO = os.path.join(HOME, ".unsloth", "studio")

# 1) Setting KEYS ONLY from app_settings / chat_settings (never value_json --
#    we want the switch's name, not anyone's stored values)
try:
    db_path = os.path.join(STUDIO, "studio.db")
    con = sqlite3.connect("file:" + db_path.replace("\\", "/") + "?mode=ro", uri=True)
    cur = con.cursor()
    for tbl in ("app_settings", "chat_settings"):
        try:
            rows = [r[0] for r in cur.execute("SELECT key FROM " + tbl + " ORDER BY key")]
            out[tbl + "_keys"] = rows
        except Exception as ex:
            out[tbl + "_keys"] = "ERROR: " + str(ex)[:150]
    con.close()
except Exception as ex:
    out["settings_keys"] = "ERROR: " + str(ex)[:200]

# 2) Newest server + backend logs: lines mentioning the remote feature
pat = re.compile(r"remote|tunnel|cloudflar", re.I)
log_hits = []
candidates = []
for sub in ("logs", os.path.join("logs", "server")):
    d = os.path.join(STUDIO, sub)
    if os.path.isdir(d):
        for fn in os.listdir(d):
            if fn.lower().endswith(".log"):
                p = os.path.join(d, fn)
                try:
                    candidates.append((os.path.getmtime(p), p))
                except Exception:
                    pass
candidates.sort(reverse=True)
for _, p in candidates[:3]:
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for lineno, line in enumerate(f, 1):
                if pat.search(line):
                    log_hits.append(p.replace(HOME, "~") + ":" + str(lineno)
                                    + " " + line.strip()[:170])
                if len(log_hits) >= 40:
                    break
    except Exception:
        continue
    if len(log_hits) >= 40:
        break
out["log_files_checked"] = [p.replace(HOME, "~") for _, p in candidates[:3]]
out["log_hits"] = log_hits if log_hits else "(none)"

# 3) The Unsloth CLI's own help text (information only -- a Typer CLI's
#    --help prints usage and exits; it does not start the app)
def run_cli(args, timeout=60):
    cmd = [os.path.join(STUDIO, "bin", "unsloth.cmd")] + args
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=STUDIO)
        return ((r.stdout or "") + (r.stderr or ""))[:3000]
    except Exception as ex:
        return "ERROR: " + str(ex)[:200]

help_text = run_cli(["--help"])
out["cli_help"] = help_text
# If the help names a promising subcommand, fetch its help too (help only)
for sub in ("studio", "serve", "server", "remote", "app"):
    if re.search(r"(^|\s)" + sub + r"(\s|$)", help_text):
        out["cli_help_" + sub] = run_cli([sub, "--help"])
        break

print(json.dumps(out, indent=1))
