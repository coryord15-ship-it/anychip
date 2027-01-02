# batch2-finalcheck.py -- verify the PC is left
# clean: no llama processes, LM Studio up and
# empty, its Q3 concrete config still present,
# GPU at idle baseline, Lemonade build on disk.
# Read-only. ASCII only.
import json
import os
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
print("LM Studio procs:",
      ps("Get-Process | Where-Object { $_.ProcessName "
         "-like '*LM Studio*' } | Measure-Object | "
         "ForEach-Object { $_.Count }"), flush=True)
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
    print("LM API up; loaded:", loaded if loaded
          else "(none)", flush=True)
except Exception as e:
    print("LM API check failed:", repr(e), flush=True)

cfg = (r"~\.lmstudio\.internal"
       r"\user-concrete-model-default-config\unsloth"
       r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
       r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL"
       r".gguf.json")
print("Q3 concrete config exists:", os.path.exists(cfg),
      flush=True)
lem = r"D:\YourProject\moe-arm2\lemonade-b1391"
print("lemonade folder:", lem, "exists:",
      os.path.isdir(lem), flush=True)
if os.path.isdir(lem):
    print("  contents:", sorted(os.listdir(lem)),
          flush=True)
print("GPU:",
      ps("$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
         "Dedicated Usage').CounterSamples | "
         "Measure-Object -Property CookedValue -Sum; "
         "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
         "Shared Usage').CounterSamples | "
         "Measure-Object -Property CookedValue -Sum; "
         "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)",
         timeout=45), flush=True)
print("RAM free GB:",
      ps("(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"), flush=True)
print("C free GB:", ps("(Get-PSDrive C).Free/1GB"),
      flush=True)
print("BATCH2-FINALCHECK DONE", flush=True)
