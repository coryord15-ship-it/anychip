# n6-recon.py -- N6 prep: gate snapshot + scoped search
# for saved real session material (Q-tip / session logs)
# under D:\YourProject, depth-capped. ASCII only.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LM = "http://127.0.0.1:1298"
SERVER = (r"D:\YourProject\moe-arm2\vulkan-official"
          r"\b12843\llama-server.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")


def http(base, path, timeout=15):
    req = urllib.request.Request(base + path)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def lm_loaded():
    found = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("state") == "loaded" and "id" in node:
                found.append(node["id"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(http(LM, "/api/v0/models"))
    return found


def ram_free_gb():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    try:
        return float((r.stdout or "0").strip().replace(",", ""))
    except ValueError:
        return -1.0


def gpu_mem():
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
            capture_output=True, text=True, timeout=45)
        parts = (r.stdout or "").strip().replace(",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


print("server exists:", os.path.isfile(SERVER), flush=True)
print("model exists:", os.path.isfile(Q3), flush=True)
try:
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)

# ---- scoped search for saved session material ----
KEYS = ("session", "qtip", "q-tip", "q_tip", "conversation",
        "chatlog", "chat-log")
ROOT = r"D:\YourProject"
hits = []
t0 = time.time()
scanned = 0
for dirpath, dirnames, filenames in os.walk(ROOT):
    depth = dirpath[len(ROOT):].count(os.sep)
    if depth >= 3:
        dirnames[:] = []
    # skip heavy/irrelevant trees
    dirnames[:] = [d for d in dirnames
                   if d.lower() not in
                   ("node_modules", ".git", "venv", ".venv",
                    "__pycache__", "library", "models")]
    scanned += len(filenames)
    for fn in filenames:
        low = fn.lower()
        if low.endswith(".jsonl") or \
                any(k in low for k in KEYS):
            p = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(p)
            except OSError:
                sz = -1
            hits.append((p, sz))
    if time.time() - t0 > 120:
        print("search time-capped at 120 s", flush=True)
        break
print(f"scanned {scanned} filenames; {len(hits)} candidate "
      "session files:", flush=True)
for p, sz in hits[:60]:
    print(f"  {sz:>12}  {p}", flush=True)

# also: LM Studio conversations folder (quick, one level)
for cand in (r"~\.lmstudio\conversations",
             r"~\.lmstudio\projects"):
    if os.path.isdir(cand):
        subs = os.listdir(cand)
        print(f"{cand}: {len(subs)} entries, first: "
              f"{subs[:5]}", flush=True)
    else:
        print(f"{cand}: absent", flush=True)

print("N6-RECON DONE", flush=True)
