# ext-e2-finalcheck.py -- post-E2 state verification.
# Read-only. ASCII only.
import json
import subprocess
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
LM = "http://127.0.0.1:1298"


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


r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-Process llama-server,llama-bench,test-backend-ops "
     "-ErrorAction SilentlyContinue | ForEach-Object { "
     "$_.ProcessName + ' ' + $_.Id }"],
    capture_output=True, text=True, timeout=60)
print("llama procs:", (r.stdout or "").strip() or "(none)",
      flush=True)
print("LM loaded:", lm_loaded() or "(none)", flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)
print("E2 FINALCHECK DONE", flush=True)
