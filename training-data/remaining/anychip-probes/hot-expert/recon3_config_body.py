# Recon 3: hunt the standing Q-tip launch config by strong needles.
# Any text-ish file containing the model name AND a server launch, outside
# the Dropbox job/results trees. Plus Task Scheduler + Startup listings,
# and a grep of the Joe Link agent's own files.
import json, os, subprocess

MODEL_NEEDLE = "Qwen4-35B-A3B"
hits = []

def scan_file(path):
    try:
        sz = os.path.getsize(path)
        if sz > 3_000_000 or sz == 0:
            return
        with open(path, "rb") as f:
            raw = f.read()
        text = raw.decode("utf-8", errors="ignore")
    except Exception:
        return
    if MODEL_NEEDLE in text and ("llama-server" in text or "llama_server" in text):
        lines = [ln.strip()[:400] for ln in text.splitlines()
                 if ("moe" in ln.lower() or "llama-server" in ln
                     or "TENSILE" in ln or MODEL_NEEDLE in ln)][:14]
        hits.append({"path": path, "lines": lines})

SKIP_DIRS = {"jobs", "node_modules", ".git", "__pycache__",
             "$recycle.bin", "system volume information", "models"}
DROPBOX_JOE = r"d:\dropbox\dropbox\joe-link"

def walk(root, max_depth):
    if not os.path.isdir(root):
        return
    base = root.rstrip("\\").count("\\")
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath.rstrip("\\").count("\\") - base
        low = dirpath.lower()
        dirnames[:] = [d for d in dirnames if d.lower() not in SKIP_DIRS]
        if low.startswith(DROPBOX_JOE) and os.path.basename(dirpath).lower() != "joe-link":
            # inside joe-link tree but below root: only root files wanted
            if depth >= 1:
                dirnames[:] = []
        if depth >= max_depth:
            dirnames[:] = []
        for fn in filenames:
            scan_file(os.path.join(dirpath, fn))

walk(r"D:\tools", 5)
walk(r"D:\Joe", 4)
walk(r"~", 5)
walk(r"D:\Dropbox\Dropbox\joe-link", 1)

out = {"model_launch_hits": hits}

# Joe Link agent home files: grep for 'llama' mentions
agent_hits = []
for fn in ["joe-link.py", "joe_link.py", "resources_server.py", "config.json"]:
    p = os.path.join(r"D:\Dropbox\Dropbox\joe-link", fn)
    if os.path.isfile(p):
        try:
            t = open(p, errors="ignore").read()
            ls = [ln.strip()[:200] for ln in t.splitlines() if "llama" in ln.lower()][:8]
            if ls:
                agent_hits.append({"file": fn, "lines": ls})
        except Exception:
            pass
out["agent_llama_mentions"] = agent_hits

# Scheduled tasks mentioning llama/qtip/model
try:
    r = subprocess.run(["schtasks", "/query", "/fo", "CSV", "/nh"],
                       capture_output=True, text=True, timeout=60)
    out["tasks_llama"] = [ln.strip()[:200] for ln in r.stdout.splitlines()
                          if any(k in ln.lower() for k in ("llama", "qtip", "q-tip", "qwen"))][:10]
except Exception as e:
    out["tasks_llama"] = f"ERR {e}"

# Startup folders
for d in [os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"),
          r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\StartUp"]:
    try:
        out.setdefault("startup", []).append({d: sorted(os.listdir(d))})
    except Exception as e:
        out.setdefault("startup", []).append({d: f"ERR {e}"})

print("RESULT " + json.dumps(out))
