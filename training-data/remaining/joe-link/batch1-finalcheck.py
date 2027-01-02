# batch1-finalcheck.py -- verify the PC is left clean
# after Batch 1: no llama-server processes, LM Studio
# running empty, GPU at idle baseline, RAM free noted.
# Read-only. ASCII only.
import json
import subprocess
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
LM = "http://127.0.0.1:1298"


def http(path, timeout=15):
    req = urllib.request.Request(LM + path)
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

    walk(http("/api/v0/models"))
    return found


r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-Process | Where-Object { $_.ProcessName -match "
     "'llama|LM Studio' } | ForEach-Object { "
     "'{0} pid={1} WS={2:N0} MB' -f $_.ProcessName, $_.Id, "
     "($_.WorkingSet64/1MB) }"],
    capture_output=True, text=True, timeout=60)
print("llama / LM Studio processes:", flush=True)
print((r.stdout or "").strip() or "(none)", flush=True)

r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "(Get-CimInstance Win32_OperatingSystem) | "
     "ForEach-Object { '{0:N1}' -f "
     "($_.FreePhysicalMemory/1MB) }"],
    capture_output=True, text=True, timeout=60)
print("RAM free (GB):", (r.stdout or "").strip(), flush=True)

r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
     "Dedicated Usage').CounterSamples | Measure-Object "
     "-Property CookedValue -Sum; "
     "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
     "Shared Usage').CounterSamples | Measure-Object "
     "-Property CookedValue -Sum; "
     "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
    capture_output=True, text=True, timeout=60)
print("GPU (ded, shared MB):", (r.stdout or "").strip(),
      flush=True)

try:
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM API error:", repr(e), flush=True)
print("BATCH1-FINALCHECK DONE", flush=True)
