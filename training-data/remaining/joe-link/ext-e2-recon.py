# ext-e2-recon.py -- locate Lemonade llama-server.exe and
# test-backend-ops in the lemonade-b1391 tree; gate reading.
# Read-only. ASCII only.
import json
import os
import subprocess
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\lemonade-b1391"
LM = "http://127.0.0.1:1298"

print("=== tree recon:", ROOT, "===", flush=True)
hits = {"server": [], "bench": [], "backend_ops": [],
        "other_exe": []}
for dp, dn, fn in os.walk(ROOT):
    for f in fn:
        low = f.lower()
        if low == "llama-server.exe":
            hits["server"].append(os.path.join(dp, f))
        elif low == "llama-bench.exe":
            hits["bench"].append(os.path.join(dp, f))
        elif "backend-ops" in low:
            hits["backend_ops"].append(os.path.join(dp, f))
        elif low.endswith(".exe"):
            hits["other_exe"].append(os.path.join(dp, f))
for k, v in hits.items():
    print(f"{k}: {v}", flush=True)

for exe in hits["server"]:
    try:
        r = subprocess.run([exe, "--version"],
                           capture_output=True, text=True,
                           timeout=60)
        print(f"--version {exe}:",
              ((r.stdout or "") + (r.stderr or "")).strip(),
              flush=True)
    except Exception as e:
        print("version call failed:", repr(e), flush=True)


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


try:
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)
r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-Process llama-server,llama-bench,test-backend-ops "
     "-ErrorAction SilentlyContinue | ForEach-Object { "
     "$_.ProcessName + ' ' + $_.Id }"],
    capture_output=True, text=True, timeout=60)
print("llama procs:", (r.stdout or "").strip() or "(none)",
      flush=True)
print("E2 RECON DONE", flush=True)
