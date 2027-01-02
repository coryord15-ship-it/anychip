# batch2-idleprobe.py -- read-only state probe for
# Batch 2's wait-for-idle phase: llama processes,
# C: free space, D: free space, GPU counters, LM
# loaded list. ASCII only.
import json
import subprocess
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
LM = "http://127.0.0.1:1298"


def ps(cmd, timeout=60):
    r = subprocess.run(["powershell", "-NoProfile",
                        "-Command", cmd],
                       capture_output=True, text=True,
                       timeout=timeout)
    return (r.stdout or "").strip()


print("llama procs:",
      ps("Get-Process | Where-Object { $_.ProcessName "
         "-like '*llama*' } | ForEach-Object { "
         "$_.ProcessName + ':' + $_.Id }") or "(none)",
      flush=True)
print("C free GB:",
      ps("(Get-PSDrive C).Free/1GB"), flush=True)
print("D free GB:",
      ps("(Get-PSDrive D).Free/1GB"), flush=True)
print("GPU:",
      ps("$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
         "Dedicated Usage').CounterSamples | "
         "Measure-Object -Property CookedValue -Sum; "
         "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
         "Shared Usage').CounterSamples | "
         "Measure-Object -Property CookedValue -Sum; "
         "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)",
         timeout=45), flush=True)
try:
    req = urllib.request.Request(LM + "/api/v0/models")
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode())
    loaded = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("state") == "loaded" and "id" in node:
                loaded.append(node["id"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    print("LM loaded:", loaded if loaded else "(none)",
          flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)
print("BATCH2-IDLEPROBE DONE", flush=True)
