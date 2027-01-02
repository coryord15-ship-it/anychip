import os, re, json, sqlite3, subprocess, urllib.request

out = {}
HOME = r"~"
STUDIO = os.path.join(HOME, ".unsloth", "studio")

SECRET_KEY = re.compile(r"key|token|secret|password|auth|credential", re.I)
LONG_BLOB = re.compile(r"[A-Za-z0-9_\-]{48,}")

def redact(key, val):
    if val is None:
        return None
    s = str(val)
    if SECRET_KEY.search(key):
        return "<redacted: secret-like key>"
    s = LONG_BLOB.sub(lambda m: m.group(0)[:4] + "...<masked>", s)
    return s[:600]

# 1) Every setting Studio stores: app_settings + chat_settings (values are
#    configuration; secret-looking entries are masked, credential tables
#    are never touched)
try:
    con = sqlite3.connect(
        "file:" + os.path.join(STUDIO, "studio.db").replace("\\", "/") + "?mode=ro",
        uri=True)
    cur = con.cursor()
    for tbl in ("app_settings", "chat_settings"):
        rows = {}
        for k, v in cur.execute("SELECT key, value_json FROM " + tbl + " ORDER BY key"):
            if k.startswith("chat-generation-run-tombstone:"):
                continue  # housekeeping noise, not settings
            rows[k] = redact(k, v)
        out[tbl] = rows
    con.close()
except Exception as ex:
    out["settings_error"] = str(ex)[:200]

# 2) The CLI's help, read as bytes (the console codepage broke text mode
#    last time) -- help only, starts nothing
def cli_help(args):
    try:
        r = subprocess.run([os.path.join(STUDIO, "bin", "unsloth.cmd")] + args,
                           capture_output=True, timeout=60, cwd=STUDIO)
        return (r.stdout + r.stderr).decode("utf-8", "replace")[:4000]
    except Exception as ex:
        return "ERROR: " + str(ex)[:150]

out["cli_help"] = cli_help(["--help"])
out["cli_help_studio"] = cli_help(["studio", "--help"])

# 3) How Studio actually launched the model: newest server log, launch lines
pat = re.compile(r"ctx|n_parallel|offload|gpu|flash|cache|slot|specul|"
                 r"llama-server|moe|batch|ubatch|threads", re.I)
log_hits = []
srv_dir = os.path.join(STUDIO, "logs", "server")
try:
    files = [os.path.join(srv_dir, f) for f in os.listdir(srv_dir)
             if f.lower().endswith(".log")]
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    out["server_log"] = files[0].replace(HOME, "~") if files else None
    if files:
        with open(files[0], "r", encoding="utf-8", errors="replace") as f:
            for lineno, line in enumerate(f, 1):
                if pat.search(line):
                    log_hits.append(str(lineno) + " " + line.strip()[:200])
                if len(log_hits) >= 60:
                    break
except Exception as ex:
    out["log_error"] = str(ex)[:150]
out["launch_lines"] = log_hits

# 4) The library + load state from Studio's own API (loopback is keyless)
try:
    req = urllib.request.Request("http://127.0.0.1:8888/v1/models")
    with urllib.request.urlopen(req, timeout=10) as resp:
        out["models_api"] = resp.read().decode("utf-8", "replace")[:6000]
except Exception as ex:
    out["models_api"] = "ERROR: " + str(ex)[:150]

# 5) System headroom right now
try:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command",
         "Get-CimInstance Win32_OperatingSystem | "
         "Select-Object TotalVisibleMemorySize, FreePhysicalMemory | "
         "ConvertTo-Json -Compress"],
        capture_output=True, text=True, timeout=30)
    out["memory"] = (r.stdout or "").strip()[:300]
except Exception as ex:
    out["memory"] = "ERROR: " + str(ex)[:150]

print(json.dumps(out, indent=1))
