# rocblaslt-finalcheck.py -- cleanup of MY OWN staging
# dirs (created by envtest/envtest2 under moe-arm2) and
# final state verification:
#  - no llama-server / llama-bench processes
#  - vendor bin UNCHANGED: TensileLibrary* count == 881,
#    no hipblaslt dir appeared
#  - LM Studio loaded models == none
#  - RAM free reported
# ASCII only.
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VENDOR_BIN = (r"~\.lmstudio\extensions"
              r"\backends\vendor\win-llama-rocm-vendor-v6"
              r"\bin")
STAGES = [r"D:\YourProject\moe-arm2\hipblaslt-stage-gfx1201",
          r"D:\YourProject\moe-arm2\hipblaslt-stage2-gfx1201"]

for s in STAGES:
    if os.path.isdir(s):
        shutil.rmtree(s)
        print("removed staging:", s, flush=True)
    else:
        print("staging already absent:", s, flush=True)

r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-Process | Where-Object { $_.ProcessName -like "
     "'*llama*' } | ForEach-Object { $_.ProcessName + ' ' "
     "+ $_.Id }"],
    capture_output=True, text=True, timeout=60)
procs = (r.stdout or "").strip()
print("llama processes:", procs if procs else "(none)",
      flush=True)

n = 0
for dp, dn, fn in os.walk(VENDOR_BIN):
    n += sum(1 for f in fn
             if f.lower().startswith("tensilelibrary"))
print("vendor TensileLibrary* count:", n, "(was 881)",
      flush=True)
print("vendor hipblaslt dir exists:",
      os.path.isdir(os.path.join(VENDOR_BIN, "hipblaslt")),
      flush=True)
print("vendor top level:",
      sorted(os.listdir(VENDOR_BIN)), flush=True)

r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "(Get-CimInstance Win32_OperatingSystem) | "
     "ForEach-Object { '{0:N1}' -f "
     "($_.FreePhysicalMemory/1MB) }"],
    capture_output=True, text=True, timeout=60)
print("RAM free GB:", (r.stdout or "").strip(), flush=True)
print("FINALCHECK DONE", flush=True)
