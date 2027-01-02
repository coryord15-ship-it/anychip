# moe-arm2-finalcheck.py -- verify clean final state: no
# llama-server processes alive, LM Studio empty, RAM free.
import json
import subprocess
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
LM = "http://127.0.0.1:1298"

r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-Process | Where-Object { $_.ProcessName -like "
     "'*llama*' } | ForEach-Object { $_.ProcessName + ' ' "
     "+ $_.Id }"],
    capture_output=True, text=True, timeout=60)
procs = (r.stdout or "").strip()
print("llama processes:", procs if procs else "(none)",
      flush=True)

try:
    req = urllib.request.Request(LM + "/api/v0/models")
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode())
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

    walk(data)
    print("LM loaded:", found if found else "(none)", flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)

r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "(Get-CimInstance Win32_OperatingSystem) | "
     "ForEach-Object { '{0:N1} GB free' -f "
     "($_.FreePhysicalMemory/1MB) }"],
    capture_output=True, text=True, timeout=60)
print("RAM:", (r.stdout or "").strip(), flush=True)
print("FINALCHECK DONE", flush=True)
