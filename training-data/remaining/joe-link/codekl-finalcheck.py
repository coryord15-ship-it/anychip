# codekl-finalcheck.py -- E3: verify the PC is
# left clean after the code-KL runs: no llama
# processes, LM Studio up and empty, GPU at idle
# baseline, deliverables on disk. Read-only.
# ASCII only.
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

for p in (r"D:\YourProject\moe-arm2\kl-code-text.txt",
          r"D:\YourProject\moe-arm2\kl-code-manifest.txt",
          r"D:\YourProject\moe-arm2\base-code.kld"):
    ok = os.path.isfile(p)
    print(f"  exists={ok} size="
          f"{os.path.getsize(p) if ok else '-'}  {p}",
          flush=True)
print("GPU ded/shared MB:",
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
print("CODEKL-FINALCHECK DONE", flush=True)
